"""R7674. Freeze two-display margins and individual, unpaired choices."""

import numpy as np
import rtm_repair_memonumeric_policy as prior
import rtm_repair_memosymmetry_data as src
from rtm_repair_memoselect_policy import choose, gap

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7674, "policy")
METHODS = tuple(v.replace("masked", "rotate") for v in prior.METHODS) + (
    "fixed",
    "fixed full",
)
direct = prior.direct


def audit(d, r):
    x = r["logits"]
    if (
        x.shape != (4, 8, 1024, 2)
        or r["off"].shape != (1024, 2)
        or r["curve"].shape != (5, 80, 4)
        or r["signals"].shape != (4, 1024, 2, 6)
        or r["sideLogit"].shape != (4, 2, 1024, 2)
        or r["ordinaryError"].shape != (24,)
        or r["restoreError"].shape != (12, 9)
        or r["fixedLogits"].shape != (4, 1024, 2)
        or not all(np.isfinite(v).all() for v in r.values())
    ):
        raise ValueError("Malformed joint trace")
    np.testing.assert_array_equal(r["trainBatches"], d["trainBatches"])
    curve = r["curve"]
    np.testing.assert_allclose(
        curve[..., 0], curve[..., 1:].sum(-1), atol=1.0e-6, rtol=1.0e-6
    )
    np.testing.assert_allclose(
        curve[0, 0, 1:3], curve[3, 0, 1:3], atol=1.0e-6, rtol=1.0e-6
    )
    if curve[3:, :, 3].any() or np.min(curve[..., 3]) < 0:
        raise ValueError("Unexpected penalty")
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
        r["parameters"].shape != (5,)
        or not (r["parameters"] == n).all()
        or r["ordinaryError"].any()
        or r["restoreError"].any()
        or not np.array_equal(r["ordinaryFirst"], r["ordinaryLast"])
    ):
        raise ValueError("Unmatched parameters or recovery failure")
    idx = d["liveRows"]
    world = d["liveWorld"]
    reference = np.stack([r["off"][idx], *[x[world, k, idx] for k in range(3)]])
    live = abs(reference - r["liveLogits"])
    np.testing.assert_array_equal(live, r["liveError"])
    norms = r["liveNorm"]
    if (
        live.shape != (4, 64, 2)
        or norms.shape != (4, 64)
        or norms[0].any()
        or not norms[1:].any(1).all()
    ):
        raise ValueError("Missing full forward check")
    err = np.array(
        [
            live.max(),
            r["trainError"].max(),
            r["replayError"].max(),
            abs(r["native"] - r["off"]).max(),
        ]
    )
    if err.max() > 0.003:
        raise ValueError("Replay drift")
    for side in (0, 1):
        perm = np.arange(4) ^ (1 << side)
        np.testing.assert_array_equal(x[:, 1 + side], x[perm, 1 + side])
        np.testing.assert_array_equal(
            r["sideLogit"][:, :, :, side], r["sideLogit"][perm, :, :, side]
        )
        np.testing.assert_array_equal(
            r["signals"][:, :, side], r["signals"][perm, :, side]
        )
    return err


def assemble(off, logits, combined, position, priority, side, fixed):
    base = prior.assemble(off, logits, combined, position, priority, side)
    full = gap(fixed.reshape(4, 512, 2, 2)).T
    change = full - gap(off.reshape(512, 2, 2))[:, None]
    extra = np.stack([change, full], -1).reshape(64, 8, 4, 2)
    return np.concatenate([base, extra], axis=-1)


def singles(r):
    logits = np.stack([r["logits"][:, 0], r["logits"][:, 7], r["fixedLogits"]]).astype(
        float
    )
    return choose(logits[..., 0] - logits[..., 1])


def policy(d, raw):
    if not np.array_equal(d["rows"], src.ROWS) or len(raw) != 2:
        raise ValueError("Expected two complete captures")
    stats = np.stack([audit(d, r) for r in raw])
    direct_scores = [direct(d[k].astype(float)) for k in ("testPhi", "oldPhi")]
    split = d["oldPhi"].shape[-1]
    direct_scores.append(direct(d["testPhi"][..., split:], d["oldPhi"]))
    margins = np.stack(
        [
            assemble(
                r["off"], r["logits"], *direct_scores, r["sideLogit"], r["fixedLogits"]
            )
            for r in raw
        ]
    )
    return {
        "stats": stats,
        "singleVote": np.stack([singles(r) for r in raw]),
        "sideLogit": np.stack([r["sideLogit"] for r in raw]),
        "margins": margins,
        "vote": choose(margins),
    }


def report():
    d = io.load(src.DEST, PINS[7671])
    raw = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7672)
    ]
    return {
        "run": 7674,
        "registration": REG,
        "sources": [PINS[n] for n in range(7671, 7674)],
        "methods": METHODS,
        "layout": "Paired A minus B contrast by model, task, context, world, method. Positive means matching option indices. Direct scores receive no base subtraction. Single-display votes preserve each individual answer ordering.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
