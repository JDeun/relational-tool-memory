"""R6234. Select exactly one option before looking at other change schedules."""

import numpy as np
import rtm_repair_cap_grid as grid

base = grid.base
io = grid.io
PINS = grid.PINS
DEST = grid.data.file(6234, "cap-select")


def choose(values, options, ref):
    stable = values[:, :, 0] - ref["avg"][:, 1:, 0, ..., 0].min(1)
    advantage = ref["windows"][:, 1:, 1, ..., 0].min(1) - values[:, :, 3]
    response = ref["windows"][:, 0, 2, ..., 0] - values[:, :, 4]
    cost = values[:, :, :2].mean(2)
    growth = cost - ref["local"][..., 0]
    violations = np.stack(
        [stable - 0.03, 0.03 - advantage, 0.03 - response, growth - 0.005], -1
    )
    worst = np.maximum(violations.max((1, 2, 3, 4)), 0)
    objective = cost.mean((1, 2, 3))
    recovery = values[:, :, 4].mean((1, 2, 3))
    ranking = np.lexsort((options[:, 1], options[:, 0], recovery, objective, worst))
    return {
        "rank": ranking,
        "excess": violations,
        "worst": worst,
        "mean": objective,
        "recovery": recovery,
        "selected": options[ranking[0]],
    }


def report():
    x = io.load(grid.DEST, PINS[6233])
    ref = io.load(base.DEST, PINS[6231])
    result = choose(x["values"], x["options"], ref)
    return {
        "run": 6234,
        "registration": grid.REG,
        "sources": [PINS[6233], PINS[6231]],
        "selected": result["selected"].tolist(),
        "layout": "Minimize worst positive exceedance then mean cost, immediate recovery cost, hazard and bound. Signed exceedance by option, cohort, seed, model, then stable, change, recovery, overall.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
