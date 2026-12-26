"""R6128. Actual held interventions in each recorded cohort."""

import numpy as np
import rtm_repair_group_plan as plan
import rtm_repair_source_baseline as prior

PINS = plan.PINS
io = plan.io
data = plan.data
DEST = plan.file(6128, "group-actions")
SETS = (data.data.base, data.data.older, data.data)


def run(prob, buy):
    batches = []
    for i, mod in enumerate(SETS):
        sl = slice(i * 12, (i + 1) * 12)
        batches.append(
            prior.run(
                prob[:, :, sl], buy[:, :, sl], mod.tools()[-12:], mod.schedule()[-12:]
            )
        )
    return {k: np.concatenate([x[k] for x in batches], axis=2) for k in batches[0]}


def report():
    v = io.load(plan.DEST, PINS[6127])
    for key, x in plan.report()[1].items():
        np.testing.assert_array_equal(x, v[key])
    own = run(v["prob"], v["buy"])
    matched = run(v["prob"], v["fixed"])
    if not (matched["probe"] == matched["probe"][:, 3:4]).all():
        raise ValueError("Matched inspections differ")
    return {
        "run": 6128,
        "registration": data.REG,
        "source": PINS[6127],
        "arms": plan.ARMS,
        "layout": "Each policy and group buys one observation. Fixed site replay is an independent budget.",
    }, {**own, **{"fixed_" + k: x for k, x in matched.items()}}


if __name__ == "__main__":
    io.save(DEST, *report())
