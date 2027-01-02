"""R6708. Apply both mandatory comparisons without reselecting a winner."""

import numpy as np
import rtm_repair_nextcheck_paths as paths

src = paths.src
io = src.io
PINS = src.PINS
DEST = src.file(6708, "decision")


def decide(center, interval):
    if (
        center.shape != (3, len(paths.LABELS))
        or interval.shape != (2, *center.shape)
        or not np.isfinite(center).all()
        or not np.isfinite(interval).all()
        or (interval[0] > interval[1]).any()
    ):
        raise ValueError("Invalid intervals")
    # The last row (random) is descriptive only.
    return np.concatenate(
        (
            center[:2, :2] >= 0.001,
            interval[0, :2, :2] > 0,
            center[:2, 2:4] >= -0.001,
            center[:2, 4:5] <= 0.001,
        ),
        axis=1,
    )


def report():
    report = io.load(paths.DEST, PINS[6707])
    np.testing.assert_array_equal(report["comparisons"], [2, 1, 0])
    passed = decide(report["center"], report["interval"])
    return {
        "run": 6708,
        "registration": src.REG,
        "selection": PINS[6702],
        "freeze": PINS[6704],
        "sources": [PINS[n] for n in (6702, 6704, 6707)],
        "layout": "Rows for next-bit variance and strict alternation. Columns for mean changing reward by reader, lower bounds by reader, stable reward by reader, and changing Brier. All mandatory. A positive screen concerns delayed source choice with existing question reads only.",
    }, {
        "pass": passed,
        "keep": np.asarray(passed.all()),
        "controls": report["comparisons"][:2],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
