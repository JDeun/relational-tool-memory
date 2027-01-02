"""R7707. Freeze all single-display choices and validate paired arm integrity."""

import numpy as np
import rtm_repair_memopolar_data as src
from rtm_repair_memodisplay_policy import gap
from rtm_repair_memonumeric_policy import direct

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7707, "policy")
METHODS = (
    "symmetric",
    "original",
    "joint",
    "base difference",
    "sum",
    "left",
    "right",
    "off",
    "symmetric external",
    "original external",
    "bilinear",
    "numeric first",
    "all features",
    "side product",
    "episode",
    "relation",
    "half",
    "odd",
    "even positive",
    "even negative",
)


def audit(d, reference, r):
    x = r["logits"]
    if (
        x.shape != (4, 25, 1024, 2)
        or r["off"].shape != (1024, 2)
        or r["timing"].shape != (20, 4)
        or (r["timing"] <= 0).any()
        or r["signals"].shape != (4, 1024, 2, 6)
        or r["sideLogit"].shape != (4, 1024, 2)
        or r["ordinaryError"].shape != (24,)
        or r["restoreError"].shape != (12, 25)
        or not all(np.isfinite(v).all() for v in r.values())
    ):
        raise ValueError("Malformed interaction trace")
    for mode in ("internal", "external", "bilinear"):
        for suffix in ("_context_weight", "_metric_weight", "_direction"):
            key = mode + suffix
            np.testing.assert_array_equal(reference[key], r["frozen_" + key])
    steps = r["liveStep"]
    np.testing.assert_array_equal(steps[0], -steps[3])
    np.testing.assert_array_equal(steps[1], -steps[2])
    np.testing.assert_array_equal(steps[0], steps[4] + steps[5])
    np.testing.assert_array_equal(steps[1], steps[4] - steps[5])
    expected = np.array(
        [
            (i, j, *np.not_equal(src.WORLDS[i], src.WORLDS[j]))
            for i, j in np.ndindex(4, 4)
            if i != j
        ]
    )
    np.testing.assert_array_equal(r["transitions"], expected)
    n = 14 * r["h"].shape[-1] + 8 * d["testPhi"].shape[-1]
    if (
        r["parameters"].shape != (3,)
        or not (r["parameters"] == n).all()
        or r["ordinaryError"].any()
        or r["restoreError"].any()
        or not np.array_equal(r["ordinaryFirst"], r["ordinaryLast"])
    ):
        raise ValueError("Unmatched weights or failed restoration")
    idx = d["liveRows"]
    world = d["liveWorld"]
    live_reference = np.stack([r["off"][idx], *[x[world, k, idx] for k in range(6)]])
    live = abs(live_reference - r["liveLogits"])
    np.testing.assert_array_equal(live, r["liveError"])
    norms = r["liveNorm"]
    if (
        live.shape != (7, 64, 2)
        or norms.shape != (7, 64)
        or norms[0].any()
        or not norms[1:].any(1).all()
    ):
        raise ValueError("Missing full forward check")
    err = np.array(
        [live.max(), r["replayError"].max(), abs(r["native"] - r["off"]).max()]
    )
    if err.max() > 0.003:
        raise ValueError("Replay drift")
    for side in (0, 1):
        perm = np.arange(4) ^ (1 << side)
        for k in (4, 10):
            np.testing.assert_array_equal(x[:, k + side], x[perm, k + side])
        np.testing.assert_array_equal(
            r["sideLogit"][:, :, side], r["sideLogit"][perm, :, side]
        )
        np.testing.assert_array_equal(
            r["signals"][:, :, side], r["signals"][perm, :, side]
        )
    if (
        r["injectedNorm"].shape != (6, 24)
        or any(r[k].shape != (3, 24) for k in ("injectedKL", "injectedTop"))
        or (r["injectedKL"] < -1.0e-10).any()
        or not r["injectedNorm"].any(1).all()
    ):
        raise ValueError("Missing interference check")
    return err


def assemble(r, numeric, all_features):
    y = gap(r["logits"]).transpose(1, 0, 2)
    off = np.broadcast_to(gap(r["off"]), y[0].shape)
    orientation = 1 - 2 * src.ROWS[:, 4]

    def original(i):
        return y[i] - y[i + 4] - y[i + 5] + off

    def symmetric(i):
        return (y[i] - y[i + 1] - y[i + 2] + y[i + 3]) / 4

    def write(d):
        return d.T.repeat(2, axis=1) * orientation

    side = np.tanh(r["sideLogit"].astype(float) / 2).prod(-1) * orientation
    return np.stack(
        [
            symmetric(0),
            original(0),
            y[0],
            y[0] - off,
            y[4] + y[5] - 2 * off,
            y[4],
            y[5],
            off,
            symmetric(6),
            original(6),
            y[24],
            write(numeric),
            write(all_features),
            side,
            symmetric(12),
            symmetric(16),
            symmetric(20),
            y[0] - y[3],
            (y[0] + y[3]) / 2 - off,
            (y[1] + y[2]) / 2 - off,
        ],
        -1,
    )


def policy(d, old, raw):
    if len(raw) != 2 or not np.array_equal(d["rows"], src.ROWS):
        raise ValueError("Incomplete panel")
    stats = np.stack([audit(d, u, r) for u, r in zip(old, raw, strict=True)])
    base = d["oldPhi"]
    phi = d["testPhi"]
    scores = (direct(phi[..., base.shape[-1] :], base), direct(phi))
    margins = np.stack([assemble(r, *scores) for r in raw])
    vote = np.where(abs(margins) <= 1e-12, 0, np.sign(margins)).astype(np.int8)
    return {"margins": margins, "vote": vote, "stats": stats}


def report():
    d = io.load(src.DEST, PINS[7704])
    old = [
        io.load(src.base.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7672)
    ]
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7705)]
    return {
        "run": 7707,
        "registration": REG,
        "sources": [PINS[n] for n in (7672, 7673, 7704, 7705, 7706)],
        "methods": METHODS,
        "layout": "Model, world, single display and readout. Stats compare full forward to replay and projected native logits.",
    }, policy(d, old, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
