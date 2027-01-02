"""R7659. Freeze two-display choices and the decoder inclusion-exclusion contrast."""

import numpy as np
import rtm_repair_memonumeric_data as src
from rtm_repair_memoselect_policy import choose, gap

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7659, "policy")
METHODS = (
    "joint",
    "masked",
    "additive",
    "external",
    "bilinear",
    "combined",
    "position",
    "side product",
    "episode",
    "relation",
    "interaction",
    "left",
    "right",
    "off",
    "joint full",
    "masked full",
    "external full",
    "numeric priority",
)


def direct(phi, fallback=None):
    if phi.shape[:4] != (64, 2, 2, 2):
        raise ValueError("Missing side or world")
    c = np.einsum("iswd,isd->isw", phi[:, :, 0], phi[:, :, 1, 0] - phi[:, :, 1, 1])
    if fallback is not None:
        f = np.einsum(
            "iswd,isd->isw",
            fallback[:, :, 0],
            fallback[:, :, 1, 0] - fallback[:, :, 1, 1],
        )
        c = np.where(abs(c) > 1.0e-12, c, f)
    joint = (c[:, 0, :, None] * c[:, 1, None, :]).reshape(64, 4)
    rows = src.ROWS[::2]
    direction = 1 - 2 * (rows[:, 2] ^ rows[:, 3])
    return joint[rows[:, 0]] * direction[:, None]


def audit(d, r):
    x = r["logits"]
    if (
        x.shape != (4, 8, 1024, 2)
        or r["off"].shape != (1024, 2)
        or r["curve"].shape != (4, 80, 3)
        or r["signals"].shape != (4, 1024, 2, 6)
        or r["sideLogit"].shape != (4, 2, 1024, 2)
        or r["ordinaryError"].shape != (24,)
        or r["restoreError"].shape != (12, 8)
        or not all(np.isfinite(v).all() for v in r.values())
    ):
        raise ValueError("Malformed joint trace")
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
        r["parameters"].shape != (4,)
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


def product(side):
    if side.shape != (4, 2, 1024, 2) or not np.isfinite(side).all():
        raise ValueError("Invalid side scores")
    return np.tanh(side[:, 0].astype(float) / 2).prod(-1).reshape(4, 512, 2).mean(2).T


def assemble(off, logits, combined, position, priority, side):
    paired = gap(logits.reshape(4, 8, 512, 2, 2)).transpose(1, 2, 0)
    base = gap(off.reshape(512, 2, 2))[:, None]
    joint, left, right, external, _, episode, relation, masked = paired - base
    additive = left + right
    margins = np.stack(
        [
            joint,
            masked,
            additive,
            external,
            paired[4],
            combined,
            position,
            product(side),
            episode,
            relation,
            joint - additive,
            left,
            right,
            np.broadcast_to(base, joint.shape),
            paired[0],
            paired[7],
            paired[3],
            priority,
        ],
        -1,
    )
    if not np.isfinite(margins).all():
        raise ValueError("Invalid preference")
    return margins.reshape(64, 8, 4, len(METHODS))


def policy(d, raw):
    if not np.array_equal(d["rows"], src.ROWS) or len(raw) != 2:
        raise ValueError("Expected two complete captures")
    stats = np.stack([audit(d, r) for r in raw])
    direct_scores = [direct(d[k].astype(float)) for k in ("testPhi", "oldPhi")]
    split = d["oldPhi"].shape[-1]
    direct_scores.append(direct(d["testPhi"][..., split:], d["oldPhi"]))
    margins = np.stack(
        [assemble(r["off"], r["logits"], *direct_scores, r["sideLogit"]) for r in raw]
    )
    return {
        "stats": stats,
        "sideLogit": np.stack([r["sideLogit"] for r in raw]),
        "margins": margins,
        "vote": choose(margins),
    }


def report():
    d = io.load(src.DEST, PINS[7656])
    raw = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7657)
    ]
    return {
        "run": 7659,
        "registration": REG,
        "sources": [PINS[n] for n in range(7656, 7659)],
        "methods": METHODS,
        "layout": "Paired A minus B contrast by model, task, context, world, method. Positive means matching option indices. Direct scores receive no base subtraction.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
