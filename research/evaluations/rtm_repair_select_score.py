"""R6115. Preregistered selective-write gates, including fixed inspection sites."""

import numpy as np
import rtm_repair_select_actions as actions
import rtm_repair_select_check as independent

plan = actions.plan
data = plan.data
io = data.io
PINS = data.PINS
DEST = data.file(6115, "select-score")


def metrics(v, raw, target, far):
    p = v["prob"]
    own = raw["exact"]
    fixed = raw["fixed_exact"]

    def split(x):
        return np.stack(
            [
                x[..., mask].reshape(*p.shape[:3], -1).mean(-1)
                for mask in (np.ones_like(far), ~far, far)
            ],
            -1,
        )

    first = split((p >= 0.5) == target)
    error = split((p - target) ** 2)
    cost = split((~own) + 0.2 * v["buy"])
    paired = split((~fixed) + 0.2 * v["fixed"])
    savings = error - error[:, 8:9]
    mean = savings.mean(2)
    se = savings.std(2, ddof=1) / np.sqrt(12)

    def advantage(x):
        return (x - x[:, 8:9]).mean(2)[:, :, [0, 2]]

    gain = advantage(cost)
    same = advantage(paired)
    cheaper = (gain >= -1e-12).all(-1)
    better = (mean[:, :, 0] >= 0.01) & (mean[:, :, 0] > 2 * se[:, :, 0])
    has_joint = (v["mode"] == 2).any((-1, -2))
    passed = (
        has_joint
        & better[:, 3]
        & cheaper[:, 3]
        & cheaper[:, 0]
        & (gain[:, 0] > 1e-12).any(-1)
    )
    wins = better & cheaper & (same >= -1e-12).all(-1)
    unique = passed & wins[:, np.arange(13) != 8].all(-1)
    result = {
        "target": target,
        "far": far,
        "first": first,
        "error": error,
        "cost": cost,
        "matchedCost": paired,
        "after": split(own),
        "matched": split(fixed),
        "mean": mean,
        "se": se,
        "wins": wins,
        "passed": passed,
        "unique": unique,
    }
    for key, value in independent.verify(
        p, v["buy"], own, fixed, target, far, v["mode"]
    ).items():
        np.testing.assert_array_equal(result[key], value)
    return result


def report():
    v = io.load(plan.DEST, PINS[6113])
    raw = io.load(actions.DEST, PINS[6114])
    order = data.schedule()
    result = metrics(v, raw, order < 2, order % 2 == 1)
    return {
        "run": 6115,
        "registration": data.REG,
        "sources": [PINS[6113], PINS[6114]],
        "arms": plan.ARMS,
        "passed": bool(result["passed"].all()),
        "unique": bool(result["unique"].all()),
        "layout": "Model, arm, pair and all/near/far. Positive Brier saving favors selected internal writes. Matched always uses off probe.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
