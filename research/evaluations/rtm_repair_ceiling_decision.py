"""R6790. Necessary conditions for shared activation alone to beat direct calculation."""

import numpy as np
import rtm_repair_ceiling_bound as src

io, PINS = src.io, src.PINS
DEST = src.file(6790, "decision")


def decide(upper, needed):
    shape = (2, 2, 2, 2, 2, 4)
    if (
        upper.shape != shape
        or needed.shape != shape
        or not np.isfinite(upper).all()
        or (upper < 0).any()
        or (upper > 0.4275 + src.EPS).any()
        or needed.dtype.kind not in "iu"
        or (needed < 0).any()
        or (needed > src.N + 1).any()
    ):
        raise ValueError("Invalid bound")
    np.testing.assert_array_equal(needed == 0, upper >= src.TARGET - src.EPS)
    optimistic = upper.min(-1)
    edits = needed.max(-1)
    fails = optimistic < src.TARGET - src.EPS
    axes = (2, 3, 4)
    return {
        "optimistic": optimistic,
        "edits": edits,
        "fails": fails,
        "reject": fails.any(axes),
        "infeasible": edits > src.N,
        "predictions": np.stack(
            [fails.all(axes), (edits >= 0.02 * src.N).all(axes)], axis=-1
        ),
    }


def report():
    io.load(src.file(6789, "verify"), PINS[6789])
    raw = io.load(src.DEST, PINS[6788])
    return {
        "run": 6790,
        "registration": src.REG,
        "sources": [PINS[6788], PINS[6789]],
        "cases": src.N,
        "layout": "Old and fresh wording panels, model, seed, condition, group. Optimistic is the minimum of individual upper bounds, edits the maximum of the necessary change counts. Neither is a common attainable policy. Reject marks any mandatory failure per panel and model. Predictions test all upper bounds below one point and all change counts at least 2%.",
    }, decide(raw["upper"], raw["needed"])


if __name__ == "__main__":
    io.save(DEST, *report())
