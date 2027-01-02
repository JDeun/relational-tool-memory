"""R6219. Joint probability of true direction and pre-request belief on unpaid rows."""

import numpy as np
import rtm_repair_axis_plan as plan

io = plan.io
PINS = plan.PINS
DEST = plan.rule.plan.base.data.file(6219, "axis-mass")


def joint(prior, mask, world):
    if prior.shape[:-1] != (*world.shape[:2], *mask.shape):
        raise ValueError("Expected two onset schedules, six scenarios, phase and time")
    parts = []
    for direction in (0, 1):
        # Do not renormalize after masking. Paid requests keep their cost.
        keep = (world[:, :, None, :] == direction) & ~mask
        parts.append(np.einsum("asptk,aspt->ask", prior, keep) / (mask.size))
    y = np.stack(parts, -2)
    env = y.reshape(2, 3, 2, 2, -1).mean(2)
    out = np.concatenate([env, env.mean(1, keepdims=True)], 1)
    np.testing.assert_allclose(out.sum((-2, -1)), 0.75, atol=1e-11, rtol=0)
    return out


def report():
    a = io.load(plan.rule.DEST, PINS[6213])
    z = io.load(plan.base.path.DEST, PINS[6215])
    y = np.stack(
        [
            joint(z[pre + "_prior"], a["mask"], a["world"])
            for pre in plan.rule.plan.COHORTS
        ],
        2,
    )
    return {
        "run": 6219,
        "registration": plan.REG,
        "sources": [PINS[6213], PINS[6215]],
        "layout": "Timing, environment including equal mixture, cohort, actual direction and prior state. Uninspected mass sums to .75.",
    }, {"mass": y}


if __name__ == "__main__":
    io.save(DEST, *report())
