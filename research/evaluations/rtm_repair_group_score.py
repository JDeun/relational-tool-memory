"""R6129. Preregistered paired tests for group writes, control substitutions and uniqueness."""

import numpy as np
import rtm_repair_group_actions as actions
import rtm_repair_group_check as check

plan = actions.plan
data = plan.data
PINS = plan.PINS
io = plan.io
DEST = plan.file(6129, "group-score")


def metrics(v, a, target, far):
    prob = v["prob"]

    def split(x):
        return np.stack(
            [
                x[..., mask].reshape(*x.shape[:3], -1).mean(-1)
                for mask in (np.ones_like(far), ~far, far)
            ],
            -1,
        )

    pre = split((prob >= 0.5) == target)
    brier = split((prob - target) ** 2)
    cost = split((~a["exact"]) + 0.2 * v["buy"])
    matched = split((~a["fixed_exact"]) + 0.2 * v["fixed"])
    delta = brier - brier[:, 8:9]
    mean = delta.mean(2)
    se = delta.std(2, ddof=1) / np.sqrt(36)

    def safe(x):
        return ((x - x[:, 8:9]).mean(2)[:, :, [0, 2]] >= -1e-12).all(-1)

    certain = mean[..., 0] > 2 * se[..., 0]
    own = certain & (mean[..., 0] >= 0.01) & safe(cost)
    specific = certain & (mean[..., 0] >= 0.005)
    wins = own & safe(matched)
    result = {
        "target": target,
        "far": far,
        "pre": pre,
        "brier": brier,
        "after": split(a["exact"]),
        "matched": split(a["fixed_exact"]),
        "cost": cost,
        "fixedCost": matched,
        "mean": mean,
        "se": se,
        "wins": wins,
        "improved": own[:, [0, 3]].all(-1),
        "specific": specific[:, [11, 12]].all(-1),
        "unique": wins[:, [*range(8), 9, 10, 13, 14]].all(-1),
    }
    for key, expected in check.verify(
        prob, v["buy"], a["exact"], a["fixed_exact"], target, far
    ).items():
        np.testing.assert_array_equal(result[key], expected)
    return result


def report():
    v = io.load(plan.DEST, PINS[6127])
    a = io.load(actions.DEST, PINS[6128])
    order = np.concatenate([m.schedule()[-12:] for m in actions.SETS])
    z = metrics(v, a, order < 2, order % 2 == 1)
    return {
        "run": 6129,
        "registration": data.REG,
        "sources": [PINS[6127], PINS[6128]],
        "arms": plan.ARMS,
        "layout": "All, near and far per independent pair. Positive savings favor group writes. Exploratory prior test cohorts.",
        **{k: bool(z[k].all()) for k in ("improved", "specific", "unique")},
    }, z


if __name__ == "__main__":
    io.save(DEST, *report())
