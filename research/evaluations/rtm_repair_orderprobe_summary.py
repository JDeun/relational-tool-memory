"""R6667. Descriptive same-loss comparisons. Ineligible cells are kept separate."""

import numpy as np
import rtm_repair_orderprobe_dual as dual

data = dual.data
PINS = data.PINS
io = data.io
DEST = data.file(6667, "summary")


def report():
    y = io.load(dual.frontier.DEST, PINS[6664])
    verified = io.load(dual.DEST, PINS[6665])
    exposure = io.load(data.file(6666, "exposure"), PINS[6666])
    np.testing.assert_allclose(y["score"], verified["dual"], atol=1e-12, rtol=0)
    fresh = y["gap"][..., 0, :]
    valid = y["eligible"][..., 1]
    safe = np.where(valid[..., None], y["gap"][..., 1, :], 0)
    n = valid.sum((1, 3))
    return {
        "run": 6667,
        "registration": dual.grid.REG,
        "sources": [PINS[i] for i in (6664, 6665, 6666)],
        "layout": "Mean internal minus best direct mixture at the same realized loss. Model, condition, fixed or variable threshold. Win and one-point counts over 8 mandatory cells per model. For a 1% loss cap divide validSum by validCount only for positive counts. Descriptive on prior paths only.",
    }, {
        "gap": fresh.mean((1, 3)),
        "wins": (fresh[:, :, :2] > 1.0e-12).sum((1, 2, 3)),
        "onePoint": (fresh[:, :, :2] >= 0.01 - 1.0e-12).sum((1, 2, 3)),
        "validCount": n,
        "validSum": safe.sum((1, 3)),
        "active": exposure["count"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
