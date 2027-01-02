"""R6727. Separate gains from changing the probe and identifying a relation."""

import numpy as np
import rtm_repair_switchboard_paths as paths

src = paths.src
io, PINS = src.io, src.PINS
DEST = src.file(6727, "decision")


def decide(center, band):
    if (
        center.shape != (8,)
        or band.shape != (2, 8)
        or not np.isfinite(center).all()
        or not np.isfinite(band).all()
        or (band[0] > band[1]).any()
    ):
        raise ValueError("Invalid contrast")
    improvements = (center[:4] >= 0.01) & (band[0, :4] > 0)
    protection = center[4:] >= -0.01
    return {
        "improvement": improvements,
        "protection": protection,
        "intervention": np.asarray(improvements[:2].all()),
        "relation": np.asarray(improvements[2:].all() and protection[0]),
        "general": np.asarray(improvements.all() and protection.all()),
    }


def report():
    u = io.load(paths.DEST, PINS[6726])
    return {
        "run": 6727,
        "registration": src.REG,
        "freeze": PINS[6723],
        "sources": [PINS[6723], PINS[6726]],
        "layout": "Improvement gates for passive, balanced, independent, copy. Protection for restricted comparator, stable, replacement, alias. Intervention and relation tested independently.",
    }, decide(u["center"], u["interval"])


if __name__ == "__main__":
    io.save(DEST, *report())
