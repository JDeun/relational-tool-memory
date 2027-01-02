"""Learn how much diagnostic value to add to type belief."""

import json

import numpy as np
import rtm_repair_memodaydory_northshoretern as m
from rtm_repair_memodaydory_northshoretern import a, d

SEEDS = range(185301001, 185301005)
GRID = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0)


def terms(st):
    _, u, _, (mean, P, Q), q = st
    idx = q, np.arange(len(u))
    return u, u * abs(Q[idx] - mean * P[idx])


def fit_weight(seed, trained, n=256):
    rows = []
    for k, (st, ok, y) in enumerate(m.examples(seed, trained, n)):
        u, v = terms(st)
        rows.append(
            [z[ok] for z in (u, v, m.random(seed + 5000 + 100 * k, len(ok)), y)]
        )
    u, v, z, y = map(np.concatenate, zip(*rows))

    def error(w):
        score = u + w * v
        return int(y[m.skip(score, z, m.cut(score, z, 0.10))].sum())

    return min(GRID, key=error)


def value(st, w):
    u, v = terms(st)
    return {"memory": u + w * v}


def fit(seed, trained, n=256):
    w = fit_weight(seed, trained, n)
    data, noise = m.calibration(seed, trained, w, n, value)
    return w, m.cut(data["memory"], noise, 0.10)


def locate(seed, st, params):
    w, limit = params
    v = value(st, w)["memory"]
    return np.where(m.skip(v, m.random(seed, len(v)), limit), 3, st[-1])


def plans(seed, st, params):
    new, old = params
    opts = m.plan(seed, st, old)
    opts["learned"] = opts.pop("memory")
    opts["memory"] = locate(seed, st, new)
    return opts


def trial(seed, k, trained, params, n=256):
    row = m.trial(seed, k, trained, params, n, plans)
    row["info"]["grid"] = [
        int(GRID.index(params[0][0]) == i and k == 0) for i in range(8)
    ]
    return row


def batch(seed):
    trained = a.c.fit(seed)
    params = fit(seed, trained), m.fit(seed, trained)
    return [
        list(d.WIDTH),
        [trial(seed + 100 * k, k, trained, params) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
