"""R8801. Paired interval for both horizons on replay and fresh episodes."""

import numpy as np
import rtm_repair_memodaypending_data as data
from rtm_repair_memodayspare_score import summarize


def evaluate(obs, logs, truth, seed):
    full = summarize(obs, logs, truth, seed=seed)
    paired = {k: logs[k][[0, 2, 1, 4, 3, 6, 5]] for k in ("choice", "calls", "use")}
    short = summarize(obs, paired, truth, seed=seed)
    for k in ("interval", "delta", "signalPass"):
        full[k] = np.stack([full[k], short[k]])
    full["triggers"] = logs["trigger"].reshape(2, 2, 48, 128).sum((2, 3)).T
    full["pass"] = full["signalPass"] & full["adopt"].all(0)
    return full


def report():
    inputs = list(map(data.read, range(8798, 8801)))
    rows = [
        evaluate(*(data.row(x, i) for x in inputs), seed)
        for i, seed in enumerate((879097, 879897))
    ]
    return {
        "run": 8801,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8798, 8801)],
        "arms": data.ARMS,
        "layout": "Original replay, independent replication. Intervals per 16/4 window against original exploration and spare monitoring without release signal. Pass additionally requires both panel budgets.",
    }, data.pack(rows)


if __name__ == "__main__":
    data.io.save(data.file(8801, "score"), *report())
