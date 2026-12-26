"""R6558. Keep each trajectory intact when estimating channel effects."""

import numpy as np
import rtm_repair_drift_compare as compare
import rtm_repair_drift_uncertainty as uncertainty

io = compare.io
PINS = compare.PINS
DEST = compare.score.data.file(6558, "resample")


def report():
    y = io.load(compare.DEST, PINS[6556])
    center, interval, se = uncertainty.bootstrap(y["path"])
    np.testing.assert_allclose(
        center[:, :3], y["diff"].mean((1, -1)), rtol=0, atol=1e-12
    )
    return {
        "run": 6558,
        "registration": compare.ablate.channels.REG,
        "freeze": compare.FREEZE,
        "sources": [PINS[6556]],
        "seed": uncertainty.SEED,
        "reps": uncertainty.REPS,
        "layout": "R6544 resampling contrasts full with relation, individual, equal split, full routeHalf and best full external and fixed controls.",
    }, {"center": center, "interval": interval, "se": se}


if __name__ == "__main__":
    io.save(DEST, *report())
