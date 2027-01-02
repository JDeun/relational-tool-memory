"""R6114. Execute independent and site-matched inspection policies."""

import numpy as np
import rtm_repair_select_plan as plan
import rtm_repair_source_baseline as prior

data = plan.data
PINS = data.PINS
io = plan.io
DEST = data.file(6114, "select-actions")


def frozen():
    v = io.load(plan.DEST, PINS[6113])
    for key, x in plan.report()[1].items():
        np.testing.assert_array_equal(x, v[key])
    return v


def report():
    v = frozen()
    pairs, order = data.tools(), data.schedule()
    own = prior.run(v["prob"], v["buy"], pairs, order)
    same = prior.run(v["prob"], v["fixed"], pairs, order)
    if not (same["probe"] == same["probe"][:, 3:4]).all():
        raise ValueError("Matched observations differ")
    return {
        "run": 6114,
        "registration": data.REG,
        "sources": [PINS[6110], PINS[6113]],
        "arms": plan.ARMS,
        "layout": "Own-only and off-matched observations are separate protocols. Each has one actual probe per pair per arm and four repairs.",
    }, {**own, **{"fixed_" + k: x for k, x in same.items()}}


if __name__ == "__main__":
    io.save(DEST, *report())
