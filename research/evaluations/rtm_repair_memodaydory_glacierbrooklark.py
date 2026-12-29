"""Charge eight probes to either history under matched exogenous draws."""

import json

import numpy as np
import rtm_repair_memodaydory_reedvalleyhawk as a

SEEDS = range(174501001, 174501005)


def draw(seed, k, n, coef):
    rng = np.random.default_rng(seed + 16000)
    site = 2 if k >= 6 else 0
    old, new = a.transfer.deploy(rng, site, 2 * n)
    if k // 2 == 1:
        new = -new

    def read(d, z):
        return a.f.evidence(a.h.fixture(d, z, 4), coef)

    def first(z):
        return read(np.random.default_rng(seed + 14000), z)

    log = first(old), read(rng, new)
    eight = np.concatenate([first(new), log[1]])
    return site, -new if k // 2 == 2 else new, log, eight


def trial(seed, k, trained, params, n=2048):
    site, new, log, eight = draw(seed, k, n, trained[0])
    p, r, others, x = a.infer(log, params, site)
    others["eight"] = a.f.filter3(eight, 0)
    others["pool"] = a.f.filter3(np.concatenate(log), 0)
    return a.report(
        seed,
        k,
        n,
        trained,
        new,
        p,
        r,
        others,
        {"agreement": [int((~x).sum()), int(x.sum())]},
    )


def batch(seed):
    trained = a.c.fit(seed)
    params = a.train(seed, trained[0])
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
