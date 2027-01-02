"""Does preserving dependence change an actual choice, prediction or both?"""

import json

import numpy as np
import rtm_repair_memodaydory_foggyrail as a
import rtm_repair_memodaydory_mulberrylark as m

s, f, h, t = a.s, a.f, a.h, a.t
SEEDS = range(92101001, 92101017)


def assess(net, k, w, v, g, r):
    tables, idx = m.approximations(s.table(k, w))
    tables["remove"] = np.ones(16) / 16
    ids = {key: a.select(net, r, g, v.task, p) for key, p in tables.items()}
    log = {key: t.execute(v, r, j) for key, j in ids.items()}
    scores = {key: a.read(net, log[key], g, p) for key, p in tables.items()}
    scores["tree_act"] = a.read(net, log["tree"], g, tables["exact"])
    scores["tree_read"] = a.read(net, log["exact"], g, tables["tree"])
    counts = {}

    def pred(x):
        return t.c.take(x, v.task) >= 0

    for name, j in ids.items():
        counts[name] = [
            int((j != ids["exact"]).sum()),
            int((pred(scores[name]) != pred(scores["exact"])).sum()),
        ]
    return {"scores": h.grade(v, scores, "exact"), "counts": counts, "tree": idx}


def trial(seed):
    rng = np.random.default_rng(seed)
    net, rho = t.train(rng)
    k = f.kernel(rho)
    wires = f.links(rng)
    return [
        assess(net, k, *t.experiment(rng, net, k, wires, i, j, 128)) for i, j in t.PATHS
    ]


def study(seeds=SEEDS):
    return h.report([trial(i) for i in seeds], seeds, "tree", 128)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
