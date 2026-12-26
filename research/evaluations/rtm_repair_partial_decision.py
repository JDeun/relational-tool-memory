"""R6765. Test partial resets against the two registered matched controls."""

import numpy as np
import rtm_repair_partial_paths as paths

src = paths.src
io, PINS = src.io, src.PINS
DEST = src.file(6765, "decision")


def decide(center, interval, restored):
    center, interval, restored = map(np.asarray, (center, interval, restored))
    if (
        center.shape != (5, len(paths.LABELS))
        or interval.shape != (2, *center.shape)
        or not np.isfinite(center).all()
        or not np.isfinite(interval).all()
        or (np.abs(center) > 1).any()
        or (np.abs(interval) > 1).any()
        or (interval[0] > interval[1]).any()
        or restored.shape != ()
        or restored.dtype.kind != "b"
    ):
        raise ValueError("Invalid paired estimates or restoration flag")
    gain = center[:2, 0] >= 0.01
    positive = interval[0, :2, 0] > 0
    protect = center[:2, 1:4] >= -0.01
    passed = gain.all() and positive.all() and protect.all() and restored.item()
    return {
        "gain": gain,
        "positive": positive,
        "protect": protect,
        "restored": restored,
        "passed": np.asarray(passed),
        "predictions": np.array(
            [center[0, 0] > 0, center[1, 0] < 0.01, center[0, 2] < 0]
        ),
    }


def report():
    v = io.load(paths.DEST, PINS[6764])
    frozen = io.load(src.file(6761, "predict"), PINS[6761])
    return {
        "run": 6765,
        "registration": src.REG,
        "freeze": PINS[6761],
        "sources": [PINS[n] for n in (6761, 6764)],
        "comparisons": src.READERS[1:3],
        "protection": src.SCENARIOS[:3],
        "layout": "Gain and positive lower bound on the primary endpoint. Protection on each full stream, by matched comparator. Passage also requires exact restoration. Predictions test a positive primary gain over whole, less than one percentage point over factorized, and a global swap advantage for whole. No internal model claim.",
    }, decide(v["center"], v["interval"], frozen["restored"])


if __name__ == "__main__":
    io.save(DEST, *report())
