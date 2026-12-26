"""R6130. Cohort and intervention effects with ambiguous histories retained."""

import numpy as np
import rtm_repair_group_score as score

plan = score.plan
PINS = plan.PINS
data = plan.data
io = plan.io
DEST = plan.file(6130, "group-detail")


def report():
    z = io.load(score.DEST, PINS[6129])
    v = io.load(plan.DEST, PINS[6127])
    f = io.load(data.DEST, PINS[6124])
    rows = {
        k: z[k].reshape(2, 15, 3, 12, 3).mean(-2)
        for k in ("pre", "after", "matched", "brier", "cost", "fixedCost")
    }
    group = np.stack([f[name][48:, 2:] for name in data.data.MODELS])
    same = group.max(-1) == group.min(-1)
    conflict = (group.max(-1) > 0) & (group.min(-1) < 0)
    choices = v["prob"] >= 0.5
    correct = choices == z["target"]
    gain = correct[:, 8:9] & ~correct
    loss = correct & ~correct[:, 8:9]
    return {
        "run": 6130,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6124, 6127, 6129)],
        "arms": plan.ARMS,
        "layout": "Model, arm, original/fresh/selective cohort, all/near/far. Gains and losses are paired first choices relative to each comparator.",
    }, {
        **rows,
        "same": same,
        "conflict": conflict,
        "gain": gain,
        "loss": loss,
        "revision": ((v["revision"] >= 0.5) == z["target"]).sum((-1, -2)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
