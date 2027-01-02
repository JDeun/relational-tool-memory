"""Learn a conditional transition after the last available historical check."""

import json

import numpy as np
import rtm_repair_memodaydory_cherryplainswift as t
from rtm_repair_memodaydory_cherryplainswift import a, j

SEEDS = range(176501001, 176501005)
RATES = np.array([[0.05, 0.85], [0.25, 0.65], [0.5, 0.5], [0.85, 0.05]])


def device(rng, n, risk, coef):
    old = rng.choice(a.f.SIG, n)
    late = np.where(rng.random(n) < 0.25, -old, old)
    flag = rng.integers(2, size=n)
    now = np.where(rng.random(n) < risk[flag], -late, late)
    return now, flag, (t.probes(rng, old, 6, coef), t.probes(rng, late, 2, coef))


def crossing(log):
    old = t.likelihood(log[0]) / 3
    late = t.likelihood(log[1])
    return a.solve((old * late).sum(1), (old[:, ::-1] * late).sum(1))


def training(seed, coef, n=32768):
    rng = np.random.default_rng(seed + 22000)
    now, flag, log = device(rng, n, RATES[0], coef)
    step = crossing(log)
    p = j.predict(log, step[0])
    obs = t.probes(rng, now, 1, coef)[0] * 0.5
    x, z = (p * obs).sum(1), (p[:, ::-1] * obs).sum(1)
    return [
        step,
        a.solve(x, z),
        *[a.solve(x[flag == i], z[flag == i]) for i in range(2)],
    ]


def advance(p, r):
    return p * (1 - r[:, None]) + p[:, ::-1] * r[:, None]


def infer(log, flag, params):
    rate = np.array(params)[2:, 0][flag]
    w = params[0][0]
    p = j.predict(log, w)
    post = advance(p, rate)
    expanded = j.explicit(log, w)
    ref = np.column_stack(
        [expanded[:, i] * (1 - rate) + expanded[:, 2 - i] * rate for i in range(3)]
    )
    mu = p @ a.f.SIG
    other = {
        "stale": mu,
        "pooled": mu * (1 - 2 * params[1][0]),
        "omit": mu * (1 - flag),
        "flip": mu * (1 - 2 * flag),
        "eight": a.f.filter3(np.concatenate(log), 0),
    }
    return post, ref, other, {"public": np.bincount(flag, minlength=2).tolist()}


def trial(seed, k, trained, params, n=2048):
    now, flag, log = device(
        np.random.default_rng(seed + 16000), 2 * n, RATES[k // 2], trained[0]
    )
    return a.report(seed, k, n, trained, now, *infer(log, flag, params))


def batch(seed):
    trained = a.c.fit(seed)
    params = training(seed, trained[0])
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
