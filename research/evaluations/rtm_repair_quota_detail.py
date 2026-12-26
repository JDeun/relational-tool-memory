"""R6216. Fixed-rate comparison and success conditional on genuine disagreement."""

import numpy as np
import rtm_repair_quota_path as path

rule = path.rule
io = rule.io
PINS = rule.PINS
DEST = rule.plan.base.data.file(6216, "quota-detail")


def score(y):
    error = y[..., :9]
    cost = error + 0.04 * y[..., 9:10]
    missing = 1 - y[..., 9:10]
    disagree = y[..., 10::2]
    wins = y[..., 11::2]
    observed = disagree > 0
    winrate = np.divide(wins, disagree, out=np.zeros_like(wins), where=observed)
    gain = cost[..., 3:8].min(-1) - cost[..., 0]
    memory = cost[..., 8] - cost[..., 0]
    useful = memory >= 0.03 - 1e-12
    np.testing.assert_allclose(
        cost[..., [4, 7]] - cost[..., :1], 2 * wins - disagree, atol=1e-11, rtol=0
    )
    return {
        "mean": y,
        "cost": cost,
        "unassisted": 1 - (error - 0.1 * y[..., 9:10]) / missing,
        "disagree": disagree / missing,
        "winrate": winrate,
        "defined": observed,
        "gain": gain,
        "memory": memory,
        "useful": useful,
        "distinct": useful & (gain >= 0.005 - 1e-12),
    }


def report():
    z = io.load(path.DEST, PINS[6215])
    y = np.stack([z[pre + "_value"] for pre in rule.plan.COHORTS], axis=2)
    env = y.reshape(2, 3, 2, 2, 4, 128, 2, 2, 14).mean((2, 4, 5))
    result = score(np.concatenate((env, env.mean(1, keepdims=True)), 1))
    return {
        "run": 6216,
        "registration": rule.REG,
        "sources": [PINS[6215]],
        "layout": "Timing, environment (steady, switch, return, equal mixture), cohort, seed, model, optional reader or opponent (logistic, double). Disagree is conditional on no inspection. Winrate is conditional on disagreement and defined only with positive disagreement.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
