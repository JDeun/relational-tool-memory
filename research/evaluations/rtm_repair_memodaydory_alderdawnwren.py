"""Select the first projection bank from memory and certify the second."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarfieldchat as early
from rtm_repair_memodaydory_ashenridgerail import g, t
from rtm_repair_memodaydory_cedarfieldchat import a, d, dp

SEEDS = range(190501001, 190501005)


def run(v, tool, wt, S):
    rows = np.arange(len(v.u))
    mass = tool.sum(2) * np.asarray(wt)
    den = mass.sum(0)
    first = mass.argmax(0)

    def project(ids, sign):
        p = np.zeros((len(ids), S.shape[2]))
        for j in range(5):
            p += tool[sign, ids, j, None] * S[sign, v.labels[ids, j]]
        return p * (np.asarray(wt)[sign, ids] * v.u[ids])[:, None]

    out = project(rows, first)
    out[rows, g.public(v)] += (1 - v.u) * den
    top = np.partition(out, -2, axis=1)[:, -2:]
    missed = mass[1 - first, rows] * v.u * S.max()
    safe = top[:, 1] - top[:, 0] > missed + (S.shape[2] + 1) * 1e-12 * den
    keep = np.repeat(safe.reshape(-1, 2).all(1), 2)
    sparse = g.vote(out)
    ix = rows[~keep]
    if len(ix):
        out[ix] += project(ix, 1 - first[ix])
    return g.vote(out), sparse, keep, first


def trial(seed, k, trained, n=256):
    def initial(st, safe, fee, fail, est):
        return early.decide(st, safe, fee, fail, early.train(seed, k, trained, est))

    counts = []

    def check(pred, v, w, coef, act, y, paths, model):
        S, _ = d.graph(seed + 12000, k, 0.12)
        features = d.e.inputs(v, model[1][2])
        states = []
        for x in (w, t.edit(w), w, t.edit(w)):
            wt = a.c.weights(a.h.channel(x, coef, "memory"), np.minimum(act, 2), y)
            states.append(run(v, features, wt, S))
        for left, right in zip(states[:2], states[2:]):
            for l, r in zip(left, right):
                np.testing.assert_equal(l, r)
        for key, row in zip(("memory", "after"), states[:2]):
            np.testing.assert_equal(pred[key], row[0])
        pred["short"] = states[0][0]
        pred["one"] = states[0][1]
        counts.extend(
            [
                int(states[0][2].sum()),
                int(states[1][2].sum()),
                int((states[0][3] != states[1][3]).sum()),
                int((states[0][2] != states[1][2]).sum()),
            ]
        )

    res = dp.trial(seed, k, trained, n, initial=initial, protect=check)
    res["info"]["bank"] = counts
    return res


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
