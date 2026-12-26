"""R8693. Account for the time to run the full workload, including missed answers."""

import numpy as np
import rtm_repair_memodayfresh_data as data
from rtm_repair_memodayfresh_stats import summarize


def report():
    x = data.read(8688)
    y = data.prior.read(8686)["target"]
    p = data.read(8692)
    account, state = np.divmod(x["order"], 4)
    target = y[data.prior.permutation(), account, state]
    metrics = [
        summarize(data.read(n), p["expected"][i], target)
        for i, n in enumerate((8690, 8691))
    ]
    out = {k: np.stack([m[k] for m in metrics]) for k in metrics[0]}
    speed = out["correctPerSecond"]
    p95 = out["batchMs"][..., 1]
    extra = out["incrementMiB"]
    passed = (
        p["valid"][:, :1]
        & p["valid"][:, 1:]
        & (out["interval"][..., 1] < 1)
        & (speed[:, :1] > speed[:, 1:])
        & (p95[:, :1] <= p95[:, 1:])
        & (extra[:, :1] <= extra[:, 1:])
    )
    return {
        "run": 8693,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8686, 8688, 8690, 8691, 8692)],
        "arms": data.ARMS,
        "layout": "Paired bootstrap for ratios of elapsed totals, internal divided by each other path. Cold features with resident weights. No claim of new generalization.",
    }, {**out, "target": target, "passed": passed, "efficient": passed.all(1)}


if __name__ == "__main__":
    data.io.save(data.file(8693, "score"), *report())
