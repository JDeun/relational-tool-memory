"""Independent directional replication of the probe decision, at the level of runs."""

import json
from fractions import Fraction as Q
from math import comb

import numpy as np
import rtm_repair_memodaydory_willowplover as g

d, f, h, m = g.d, g.f, g.h, g.m
SEEDS = range(78701001, 78701021)
CONTROL = ("approx", "cause")


def assess(w, param):
    s = f.track(d.prefix(w), param)
    v = g.values(s, param)
    ids = {k: z.round(12).argmax(1) for k, z in v.items()}
    scores = {k: g.predict(s, param, w, i)[0] for k, i in ids.items()}
    expected = v["pair"]
    report = {}
    for k in CONTROL:
        ix = np.arange(len(w.task))
        gain = expected[ix, ids["pair"]] - expected[ix, ids[k]]
        report[k] = [
            int((ids[k] != ids["pair"]).sum()),
            round(float(gain.sum() * 4 * 0.93 * 0.9 * 0.5), 10),
        ]
    return {"scores": m.grade(w.task, h.query(w), scores, "pair"), "change": report}


def trial(seed):
    rng = np.random.default_rng(seed)
    param = d.train(rng)
    return [assess(d.draw(rng, 128, key), param) for key in d.MODES]


def sign(values):
    pos = sum(x > 0 for x in values)
    neg = sum(x < 0 for x in values)
    n = pos + neg
    p = Q(sum(comb(n, k) for k in range(pos, n + 1)), 2**n)
    return [pos, neg, len(values) - n, str(p), p < Q(1, 40)]


def summary(rows, k):
    diff = [[t["scores"]["pair"][2] - t["scores"][k][2] for t in s] for s in rows]
    totals = list(map(sum, diff))
    env = list(map(sum, zip(*diff, strict=True)))
    return {"test": sign(totals), "delta": env, "minimum": sum(env) - max(env)}


def study(seeds=SEEDS):
    rows = [trial(seed) for seed in seeds]
    return {"stats": {k: summary(rows, k) for k in CONTROL}, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, sort_keys=True))
