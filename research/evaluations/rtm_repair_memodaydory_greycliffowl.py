"""Reconsider a public answer only across a posterior margin."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarfieldchat as early
from rtm_repair_memodaydory_cedarfieldchat import a, d, dp

SEEDS = range(190301001, 190301005)


def margin(raw, pub, base, ans, gap):
    n = np.arange(len(pub))
    den = raw.sum(1)
    lead = (raw[n, ans] - raw[n, pub]) / den
    return np.where((base == pub) & (lead < gap), pub, ans)


def guard(pred, v, w, coef, act, y, paths, trained):
    pub = dp.g.public(v)
    pred["free"] = pred["memory"]
    pred["hard"] = np.where(pred["none"] == pub, pub, pred["memory"])
    idx = np.minimum(act, 2)
    for rec, key in ((w, "memory"), (dp.t.edit(w), "after")):
        rows = a.h.channel(rec, coef, "memory")
        prior = dp.g.vote(a.c.mix(paths, a.c.weights(rows, idx, 0 * y)))
        wt = a.c.weights(rows, idx, y)
        raw = a.c.mix(paths, wt)
        new = margin(raw, pub, prior, pred[key], 0.02)
        ref = a.c.mix(paths, a.c.expand(rec, idx, y, coef))
        direct = margin(ref, pub, prior, dp.g.vote(ref), 0.02)
        np.testing.assert_array_equal(new, direct)
        if key == "memory":
            pred["direct"] = direct
            pred["output"] = margin(raw, pub, prior, pred["output"], 0.02)
            np.testing.assert_array_equal(new, pred["output"])
        pred[key] = new


def trial(seed, k, trained, n=256):
    def initial(st, safe, fee, fail, est):
        return early.decide(st, safe, fee, fail, early.train(seed, k, trained, est))

    return dp.trial(seed, k, trained, n, protect=guard, initial=initial)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
