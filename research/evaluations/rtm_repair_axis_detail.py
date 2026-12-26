"""R6221. Compare the measured single write to the aggregate information ceiling."""

import numpy as np
import rtm_repair_axis_risk as risk

plan = risk.plan
io = plan.io
PINS = plan.PINS
DEST = plan.rule.plan.base.data.file(6221, "axis-detail")


def score(cost, floor):
    old = cost[..., 0]
    best = cost[..., 3:8].min(-1)
    hard = cost[..., 9]
    room = best - floor[..., None, None]
    if (cost < floor[..., None, None, None] - 1e-11).any():
        raise ValueError("Cost below attainable floor")
    improvement = (old - best > 1e-12) & (old - hard >= 0.5 * (old - best) - 1e-12)
    return {
        "best": best,
        "room": room,
        "advantage": best - hard,
        "improved": improvement,
        "distinct": best - hard >= 0.005 - 1e-12,
        "unaided": 1 - (cost - 0.035) / 0.75,
    }


def report():
    z = io.load(risk.DEST, PINS[6220])
    prev = io.load(plan.base.DEST, PINS[6216])
    np.testing.assert_allclose(z["cost"][..., :9], prev["cost"], rtol=0, atol=1e-11)
    return {
        "run": 6221,
        "registration": plan.REG,
        "sources": [PINS[6220], PINS[6216]],
        "layout": "Timing, environment (last is the primary equal mixture), cohort, seed, model. Room is strongest comparator minus floor. Unaided retains reader axis.",
    }, score(z["cost"], z["floor"])


if __name__ == "__main__":
    io.save(DEST, *report())
