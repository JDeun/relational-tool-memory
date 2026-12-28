"""Integrate common uncertain bindings and sensor rates over two reads."""

import json
from itertools import permutations
from math import lgamma

import numpy as np
import rtm_repair_memodaydory_moorlinnet as m

SEEDS = range(53201001, 53201033)
MATCH = np.eye(3, dtype=bool)[np.array(list(permutations(range(3))))]
LG = np.array([lgamma(i + 1) for i in range(200)])


def logev(h, n):
    return LG[h] + LG[n - h] - LG[n + 1]


def moments(h, n, f):
    hits = np.where(MATCH, h, n - h).sum(2)
    score = logev(hits, 3 * n).sum(1)
    w = np.exp(score - score.max())
    odds = score.max() + np.log(w.mean()) - logev(h, n).sum()
    structural = 1 / (1 + np.exp(-odds))
    w /= w.sum()
    t = (1 + hits) / (2 + 3 * n)
    mean = np.where(MATCH, t[:, :, None], 1 - t[:, :, None])
    e = (w[:, None, None] * mean).sum(0)
    sq = mean[:, f : f + 1, :] * mean
    sq[:, f, :] += mean[:, f, :] * (1 - mean[:, f, :]) / (3 * n + 3)
    z = (w[:, None, None] * sq).sum(0)
    u = (h + 1) / (n + 2)
    v = u[f] * u
    v[f] += u[f] * (1 - u[f]) / (n + 3)
    return structural, [
        (u, u[f] * u),
        (u, v),
        (e, e[f] * e),
        (e, z),
        (structural * e + (1 - structural) * u, structural * z + (1 - structural) * v),
    ]


def joint(p, f, e, s):
    a = e[f][None, :]
    return np.stack([np.stack([1 - a - e + s, e - s], 1), np.stack([a - s, s], 1)]) * p


def run(rng, law, bad, n):
    _, (p, t) = m.history(rng, law, 1)
    if bad:
        loc = (np.arange(3), rng.integers(3, size=3))
        t[loc] = 1 - t[loc]
    prior = m.prior((1 + rng.binomial(n, p[0])) / (n + 2))
    h = rng.binomial(n, t)
    f = m.first((prior, h))
    w, models = moments(h, n, f)
    actual, true = m.evidence((p, t), f)
    scores = []
    for e, s in models:
        z = joint(prior, f, e, s)
        mass = z[:, 0].sum(1)
        val = np.column_stack(
            [mass, z.max(3).sum(2) - m.COST * mass.sum(1, keepdims=True)]
        )
        pol = val.round(12).argmax(1)
        q = cost = rep = 0.0
        for y, a in enumerate(pol):
            if a < 3:
                q += actual[y, a]
            else:
                j = a - 3
                q += true[y, j, np.arange(2), z[y, j].argmax(1)].sum()
                cost += actual[y].sum()
                if j == f:
                    rep += actual[y].sum()
        scores.append(
            [q, cost, rep, q - m.COST * cost, w, float(np.abs(s - e[f] * e).mean())]
        )
    return scores


def trial(seed):
    rng = np.random.default_rng(seed)
    return [
        [
            [
                np.mean([run(rng, law, bad, n) for _ in range(4)], axis=0)
                .round(10)
                .tolist()
                for law in m.LAWS
            ]
            for bad in (False, True)
        ]
        for n in (8, 64)
    ]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
