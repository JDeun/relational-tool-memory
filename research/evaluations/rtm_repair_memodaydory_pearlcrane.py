"""Discover a small factorization using held-out inspection likelihood, not evaluation answers."""

import json
from itertools import combinations

import numpy as np
import rtm_repair_memodaydory_steelmartin as k

g = k.g
SEEDS = range(62801001, 62801009)
SIG = g.c.LIFE @ g.SIG[1:].T % 2
OPTIONS = np.array(
    [u for u in combinations(range(7), 3) if len(set(SIG[:, u] @ g.CODES)) == 8]
)


def counts(x, y):
    h = np.zeros((8, 8), int)
    np.add.at(h, (x @ g.CODES, g.ID[y @ g.CODES]), 1)
    return h


def freq(h):
    return (h @ SIG + 0.5) / (h.sum(1, keepdims=True) + 1)


def decode(p, axes):
    dist = np.where(SIG[None, :, :], p[:, None, :], 1.0 - p[:, None, :])
    return dist[:, :, axes].prod(-1)


def select(h, val):
    p = freq(h)
    scores = (np.log(decode(p, OPTIONS)) * val[:, :, None]).sum((0, 1))
    return OPTIONS[int(scores.round(10).argmax())]


def fit(x, y):
    u = counts(x[:768], y[:768])
    v = counts(x[768:], y[768:])
    axes = select(u, v)
    p = freq(u + v)
    return (axes + 1).tolist(), {
        "selected": decode(p, axes),
        "fixed": decode(p, [0, 2, 6]),
    }


def grade(rng, e, models):
    (x, z, _), key = k.s.panel(rng, k.s.SIZES[e])
    err = k.ERR[e]
    obs = x @ g.CODES ^ (4 * (rng.random(len(x)) < err))
    arms = {name: k.mix(p, err)[obs] for name, p in models.items()}
    return g.evaluate(z, key, arms)


def trial(seed):
    rng = np.random.default_rng(seed)
    x, y = g.archive(rng, 1024)
    axes, models = fit(x, y)
    models.update(g.baselines(x, y))
    models["truth"] = g.law(g.SIG)
    return {"axes": axes, "env": [grade(rng, e, models) for e in range(4)]}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
