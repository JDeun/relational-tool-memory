"""Predict held-out checks using a mixture over marker reliability."""

import json

import numpy as np
import rtm_repair_memodaydory_silverelmtern as f
from rtm_repair_memodaydory_greenbankthrush import GRID
from rtm_repair_memodaydory_silverelmtern import b

SEEDS = range(181301001, 181301005)
RATES = np.array([[0.08, 0.82], [0.32, 0.66], [0.5, 0.5], [0.82, 0.08]])


def probe(seed, risk, coef, params, n):
    rng = np.random.default_rng(seed)
    now, flag, log = b.device(rng, n, risk, coef)
    p = b.j.predict(log, params[0][0])
    obs = b.t.probes(rng, now, 1, coef)[0] * 0.5
    return flag, (p * obs).sum(1), (p[:, ::-1] * obs).sum(1)


def combine(flag, x, y, params):
    base, wt, others = f.estimates(flag, x, y, params)
    rates = np.vstack((base, np.array(np.meshgrid(GRID, GRID)).reshape(2, -1).T))
    prior = np.r_[np.full(3, 1 / 6), np.full(len(GRID) ** 2, 0.5 / len(GRID) ** 2)]
    ll = np.log(x + (y - x) * rates[:, flag]).sum(1)
    v = np.exp(ll - ll.max()) * prior
    v /= v.sum()
    others["three"] = wt @ base
    grid = np.exp(ll[3:] - ll[3:].max())
    others["grid"] = grid @ rates[3:] / grid.sum()
    return rates, v, others


def expand(ref, flag, rates, weight):
    eye = np.eye(3)
    transitions = (1 - rates[:, :, None, None]) * eye + rates[:, :, None, None] * eye[
        ::-1
    ]
    mixture = (transitions * weight[:, None, None, None]).sum(0)
    return np.einsum("ni,nij->nj", ref, mixture[flag])


def losses(data, means):
    flag, x, y = data
    return [float(-np.log(x + (y - x) * m[flag]).mean()) for m in means]


def trial(seed, k, trained, params, n=2048):
    risk = RATES[k // 2]
    coef = trained[0]
    rates, w, other = combine(*probe(seed + 14000, risk, coef, params, 256), params)
    mean = w @ rates
    logloss = losses(
        probe(seed + 18000, risk, coef, params, 512),
        [
            mean,
            *[other[key] for key in ("three", "grid", "local", "fixed", "pooled")],
            np.full(2, 0.5),
        ],
    )
    now, flag, log = b.device(np.random.default_rng(seed + 16000), 2 * n, risk, coef)
    p = b.j.predict(log, params[0][0])
    direct = expand(b.j.explicit(log, params[0][0]), flag, rates, w)
    post = b.advance(p, mean[flag])
    return b.a.report(
        seed,
        k,
        n,
        trained,
        now,
        post,
        direct,
        f.alternatives(other, p, flag),
        {"value": mean.tolist(), "weight": [float(w[:3].sum())], "logloss": logloss},
    )


def batch(seed):
    trained = b.a.c.fit(seed)
    params = b.training(seed, trained[0])
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
