"""R7766. Count immutable decisions, current scores, and label-informed ceilings."""

import numpy as np
import rtm_repair_memogainrange_policy as p
from rtm_repair_memodisplay_score import target

io, PINS = p.io, p.PINS
LOCK = "78e03e6fa82bde4e803bea078342643a4dc09d91fb23c3087b9906d41b5fc500"
COMMIT = "da1f1b0355b1bc3686083d0912f20ca9682df781"
DEST = p.file(7766, "score")


def signs(t):
    return np.where(abs(t) <= 1e-12, 0, np.sign(t)).astype(np.int8)


def evaluate(z, raw, ref):
    bounds = z["bounds"]
    grid = z["grid"]
    if any(
        a.shape != (2, 4, 1024, 2, 2)
        or not np.isfinite(a).all()
        or (a[..., 0] > a[..., 1]).any()
        for a in (bounds, grid)
    ):
        raise ValueError("Damaged endpoints")
    edge = signs(bounds)
    fixed = (edge[..., 0] == edge[..., 1]).mean((1, 2))
    label = target()[None, :, :, None]

    def best(y):
        return ((1 + (signs(y) * label[..., None]).max(-1)) / 2).mean((1, 2))

    upper, oracle = best(bounds), best(grid)
    product = np.stack(
        [
            r["signals"][..., 3:].astype(float).sum(-1).prod(-1)
            * (1 - 2 * p.src.ROWS[:, 4])
            for r in raw
        ]
    )
    margin = np.stack([product, ref["margins"][..., 18]], -1)
    if ((margin < bounds[..., 0]) | (margin > bounds[..., 1])).any() or (
        oracle > upper
    ).any():
        raise ValueError("Actual or shared gain outside relaxation")
    vote = signs(margin)
    np.testing.assert_array_equal(vote[..., 1], ref["vote"][..., 18])
    if vote[z["forced"]].any():
        raise ValueError("Expected tie")
    current = ((1 + vote * label) / 2).mean((1, 2))
    agreement = (vote == ref["vote"][..., :1]).mean((1, 2))
    return {
        "fixed": fixed,
        "upper": upper,
        "oracle": oracle,
        "current": current,
        "agreement": agreement,
        "forced": z["forced"].mean((1, 2)),
        "limited": upper - current < 0.02,
    }


def report():
    if PINS[7765] != LOCK:
        raise ValueError("Changed bounds")
    return {
        "run": 7766,
        "registration": p.REG,
        "sources": [PINS[k] for k in (7754, 7755, 7756, 7765)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Fixed choices, optimistic independent-gain ceiling and shared-grid oracle are per-display diagnostics for explicit readouts only. No claim about the nonlinear decoder.",
    }, evaluate(io.load(p.DEST, LOCK), *p.inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
