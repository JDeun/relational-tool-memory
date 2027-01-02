"""R6720. Compare a richer diagnostic against both fixed and adaptive schedules."""

import numpy as np
import rtm_repair_bitprobe_paths as paths

src = paths.src
io = src.io
PINS = src.PINS
DEST = src.file(6720, "decision")


def decide(state, center, interval):
    if (
        state.shape != (2,)
        or center.shape != (2, 3, 6)
        or interval.shape != (2, 2, 3, 6)
        or not all(np.isfinite(x).all() for x in (state, center, interval))
        or (interval[0] > interval[1]).any()
        or ((state < 0) | (state > 1)).any()
    ):
        raise ValueError("Invalid question screen")
    recognize = state >= 0.8
    checks = np.stack(
        [
            center[..., 0] >= 0.001,
            interval[0, ..., 0] > 0,
            center[..., 1] >= -0.001,
            center[..., 2] >= -0.001,
        ],
        -1,
    )
    return {
        "recognize": recognize,
        "checks": checks,
        "beatsDirection": np.asarray(recognize.all() and checks[:, 0].all()),
        "beatsAll": np.asarray(recognize.all() and checks.all()),
    }


def report():
    z = io.load(paths.DEST, PINS[6719])
    return {
        "run": 6720,
        "registration": src.REG,
        "freeze": PINS[6716],
        "sources": [PINS[6716], PINS[6719]],
        "layout": "Recognize complete and sign-only swaps. Checks by reader, comparator (direction, DDBB, simple), requirement (mean, lower bound, stable, replacement). The direction screen does not imply an advantage over fixed schedules with access to magnitude.",
    }, decide(z["state"], z["center"], z["interval"])


if __name__ == "__main__":
    io.save(DEST, *report())
