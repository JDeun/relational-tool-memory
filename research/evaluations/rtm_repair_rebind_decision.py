"""R6714. Separate recognition, conditional recovery and mirror protection."""

import numpy as np
import rtm_repair_rebind_paths as paths

src = paths.src
io = src.io
PINS = src.PINS
DEST = src.file(6714, "decision")


def decide(state, center, interval):
    if (
        state.shape != (2,)
        or center.shape != (2, 2, 5)
        or interval.shape != (2, 2, 2, 5)
        or not all(np.isfinite(x).all() for x in (state, center, interval))
        or (interval[0] > interval[1]).any()
        or ((state < 0) | (state > 1)).any()
    ):
        raise ValueError("Invalid recovery screen")
    recognize = state >= 0.8
    checks = np.stack(
        [
            center[..., 1] >= 0.001,
            interval[0, ..., 1] > 0,
            center[..., 0] >= -0.001,
            center[..., 2] >= -0.001,
        ],
        -1,
    )
    mirror = center[:, 1, 4] >= -0.001
    conditional = recognize.all() and checks.all()
    return {
        "recognize": recognize,
        "checks": checks,
        "mirror": mirror,
        "conditional": np.asarray(conditional),
        "general": np.asarray(conditional and mirror.all()),
    }


def report():
    z = io.load(paths.DEST, PINS[6713])
    return {
        "run": 6714,
        "registration": src.REG,
        "freeze": PINS[6710],
        "sources": [PINS[6710], PINS[6713]],
        "layout": "Recognize swap and replacement separately. Checks by reader, comparator, requirement (mean, lower bound, stable, replacement). Mirror protection against sign-only per reader. Conditional assumes no mirror, general also requires mirror protection. Only a direct inference screen.",
    }, decide(z["state"], z["center"], z["interval"])


if __name__ == "__main__":
    io.save(DEST, *report())
