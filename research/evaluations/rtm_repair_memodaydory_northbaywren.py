"""Fit retention on future interventions after a possible mid-history switch."""

import json

import numpy as np
import rtm_repair_memodaydory_reedvalleyhawk as a

SEEDS = range(174701001, 174701005)


def options(log):
    x, y = log
    p = np.full_like(x[0], 1 / 3)
    early = a.i.update(p, x)
    late = a.i.update(p, y)
    full = a.i.update(early, y)
    return early, late, full, (early @ a.f.SIG) * (late @ a.f.SIG) < 0


def training(seed, coef, n=32768):
    rng = np.random.default_rng(seed + 22000)
    z = rng.choice(a.f.SIG, n)
    new = np.where(rng.random(n) < 0.25, -z, z)
    _, late, full, s = options(a.fixture(rng, z, new, coef))
    lik = a.f.evidence(a.h.fixture(rng, new, 1), coef)[0] * 0.5
    return [
        a.solve(*[(v[mask] * lik[mask]).sum(1) for v in (late, full)])
        for mask in (~s, s)
    ]


def infer(log, params):
    early, late, full, s = options(log)
    w = np.array(params)[:, 0][s.astype(int)]
    p = a.blend(late, full, w)

    def norm(v):
        return v / v.sum(1, keepdims=True)

    ref = a.blend(norm(log[1].prod(0)), norm(np.concatenate(log).prod(0)), w)
    sig = a.f.SIG
    other = {
        "target": late @ sig,
        "eight": full @ sig,
        "first": early @ sig,
        "hard": np.where(s, late @ sig, full @ sig),
    }
    return p, ref, other, {"agreement": [int((~s).sum()), int(s.sum())]}


def trial(seed, k, trained, params, n=2048):
    rng = np.random.default_rng(seed + 16000)
    z = rng.choice([-1.0, 1.0], 2 * n) if k < 6 else np.zeros(2 * n)
    late = -z if k // 2 == 1 else z
    new = -late if k // 2 == 2 else late
    log = a.fixture(rng, z, late, trained[0])
    return a.report(seed, k, n, trained, new, *infer(log, params))


def batch(seed):
    trained = a.c.fit(seed)
    params = training(seed, trained[0])
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
