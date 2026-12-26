"""R6772. Require the adaptive trust gain on each held panel separately."""

import numpy as np
import rtm_repair_mixtrust_paths as paths

src, io, PINS = paths.src, paths.io, paths.PINS
DEST = src.file(6772, "decision")


def decide(center, interval, restored):
    """The development-selected fixed reader is the sole adoption comparator."""
    center, interval, restored = map(np.asarray, (center, interval, restored))
    if (
        center.shape != (2, 4, 6)
        or interval.shape != (2, *center.shape)
        or not np.isfinite(center).all()
        or not np.isfinite(interval).all()
        or (np.abs(center) > 1).any()
        or (np.abs(interval) > 1).any()
        or (interval[0] > interval[1]).any()
        or restored.shape != (2,)
        or restored.dtype.kind != "b"
    ):
        raise ValueError("Invalid panel estimates or restoration flags")
    fixed = center[:, 0]
    gain = fixed[:, 0] >= 0.005
    positive = interval[0, :, 0, 0] > 0
    protect = fixed[:, 1:] >= -0.01
    panel = gain & positive & protect.all(axis=1) & restored
    return {
        "gain": gain,
        "positive": positive,
        "protect": protect,
        "restored": restored,
        "panel": panel,
        "passed": np.asarray(panel.all()),
        "predictions": np.array([fixed[0, 0] > 0, fixed[1, 0] < 0.005]),
    }


def report():
    stats = io.load(paths.DEST, PINS[6771])
    frozen = io.load(src.file(6768, "predict"), PINS[6768])
    return {
        "run": 6772,
        "registration": src.REG,
        "freeze": PINS[6768],
        "sources": [PINS[n] for n in (6768, 6771)],
        "panels": paths.PANELS,
        "comparison": paths.READERS[1],
        "protection": paths.LABELS[1:],
        "layout": (
            "Each panel requires a primary gain of at least 0.005 over the selected fixed "
            "mixture, a positive lower confidence bound, losses at most 0.01 in each of the "
            "five scenarios and exact restoration. Both panels must pass. Predictions test "
            "a positive primary gain on the original panel and a gain below 0.005 on the "
            "permuted panel. This comparison concerns direct computation only."
        ),
    }, decide(stats["center"], stats["interval"], frozen["restored"])


if __name__ == "__main__":
    io.save(DEST, *report())
