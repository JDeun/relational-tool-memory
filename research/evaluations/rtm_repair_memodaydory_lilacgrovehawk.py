"""Learn a switch transition from intervention likelihoods without hidden labels."""

import json

import numpy as np
import rtm_repair_memodaydory_northbaywren as c
from rtm_repair_memodaydory_northbaywren import a

SEEDS = range(176101001, 176101005)


def training(seed, coef, n=32768):
    rng = np.random.default_rng(seed + 22000)
    z = rng.choice(a.f.SIG, n)
    new = np.where(rng.random(n) < 0.25, -z, z)
    log = a.fixture(rng, z, new, coef)
    _, late, full, s = c.options(log)
    lik = a.f.evidence(a.h.fixture(rng, new, 1), coef)[0] * 0.5
    baseline = [
        a.solve(*[(v[mask] * lik[mask]).sum(1) for v in (late, full)])
        for mask in (~s, s)
    ]
    old = log[0].prod(0) / 48
    now = log[1].prod(0) * lik / 16
    return [a.solve((old * now).sum(1), (old[:, ::-1] * now).sum(1)), baseline]


def predict(log, w):
    old, new = log
    pr = a.i.update(np.full_like(old[0], 1 / 3), old)
    return a.i.update(pr * (1 - w) + w * pr[:, ::-1], new)


def explicit(log, w):
    old, new = log
    score = np.zeros_like(new[0])
    for before in range(3):
        for after in range(3):
            for flip, p in enumerate((1 - w, w)):
                if after == (2 - before if flip else before):
                    score[:, after] += (
                        p * old[:, :, before].prod(0) * new[:, :, after].prod(0)
                    )
    return score / score.sum(1, keepdims=True)


def trial(seed, k, trained, params, n=2048):
    rng = np.random.default_rng(seed + 16000)
    z = rng.choice([-1.0, 1.0], 2 * n) if k < 6 else np.zeros(2 * n)
    late = -z if k // 2 == 1 else z
    new = -late if k // 2 == 2 else late
    log = a.fixture(rng, z, late, trained[0])
    base, _, other, info = c.infer(log, params[1])
    other["blend"] = base @ a.f.SIG
    w = params[0][0]
    return a.report(
        seed, k, n, trained, new, predict(log, w), explicit(log, w), other, info
    )


def batch(seed):
    trained = a.c.fit(seed)
    params = training(seed, trained[0])
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
