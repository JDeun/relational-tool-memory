"""R6200. Resolve the prior finely and write its confidence with bounded strength."""

import numpy as np
import rtm_repair_switch_plan as base

io = base.io
PINS = base.PINS
prior = base.prior
REG = "786d1bee237c83f65c01b86a904b50cecb5ae5bb"
COHORTS = base.COHORTS
DEST = base.data.file(6200, "scale-plan")
TIMES = ((40, 88), (24, 77), (53, 104))


def index(grid):
    q = 0.05 + 0.9 * grid
    scale = (1 + np.log(q / (1 - q)) / np.log(19)) / 2
    idx = np.rint(np.stack([scale, grid]) * 32).astype(np.int64)
    if (idx < 0).any() or (idx > 32).any() or (np.diff(idx) < 0).any():
        raise ValueError("Invalid writes")
    np.testing.assert_array_equal(idx + idx[:, ::-1], np.full_like(idx, 32))
    return idx


def schedules(first, last):
    t = np.arange(128)
    a = np.stack([t < 0, t >= first, (t >= first) & (t < last)])
    return np.stack([a, ~a], axis=1).reshape(6, 128).astype(np.int8)


def report():
    a = io.load(base.DEST, PINS[6193])
    maps = index(a["fine"])
    world = np.stack([schedules(*times) for times in TIMES])
    np.testing.assert_array_equal(a["schedule"], world[0])
    return {
        "run": 6200,
        "registration": REG,
        "sources": [PINS[6193]],
        "times": TIMES,
        "layout": "Zero-based first changed and first recovered index. Prior comparison first, early and late tests next. Each uses stable, switch, return, both starting directions. Index rows are damped and linear, by current prior.",
    }, {
        "grid": a["fine"],
        "strength": np.arange(33) / 32,
        "index": maps,
        "world": world,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
