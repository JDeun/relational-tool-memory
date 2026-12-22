"""R8290. Decide permission from each pre-intervention model query independently."""

import numpy as np
import rtm_repair_memorevoke_data as d
from rtm_repair_memorevoke_gate import fit
from rtm_repair_memorevoke_replay import check

io, PINS = d.io, d.PINS
DEST = d.file(8290, "policy")


def load(j):
    name = d.MODELS[j]
    x = io.load(d.file(8288 + j, name), PINS[8288 + j])
    prev = io.load(d.p.file(8273 + j, name), PINS[8273 + j])
    return x, prev


def report():
    v = io.load(d.DEST, PINS[8287])
    rules = []
    for j in range(2):
        x, prev = load(j)
        params = fit(x["trainQuery"], v["labels"], x["testQuery"], prev["generalQuery"])
        check(x, prev, v["labels"], params)
        rules.append(params)
    data = {
        k: np.stack([r[k] for r in rules]) for k in ("allow", "scores", "threshold")
    }
    for name, r in zip(d.MODELS, rules, strict=True):
        data[name + "Direction"] = r["direction"]
    return {
        "run": 8290,
        "registration": d.REG,
        "sources": [PINS[n] for n in (8273, 8274, 8287, 8288, 8289)],
        "layout": "Training permissions only. Unit-normalized ridge direction, positive-only cosine radius. Decisions in shuffled request order, then general questions.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
