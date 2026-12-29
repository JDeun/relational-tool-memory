"""Reestimate each marker on an independent grid after deployment."""

import json

import numpy as np
import rtm_repair_memodaydory_silverelmtern as f
from rtm_repair_memodaydory_silverelmtern import b

SEEDS = range(179701001, 179701005)
GRID = np.arange(17) / 16


def infer(flag, x, z):
    return np.stack(
        [f.posterior(x[flag == i], z[flag == i], GRID[:, None]) for i in range(2)]
    )


def trial(seed, k, trained, params, n=2048):
    data = f.calibration(seed, k, trained[0], params)
    rates, wt, other = f.estimates(*data, params)
    other["three"] = wt @ rates
    for size in [16, 64]:
        other[f"prefix{size}"] = infer(*(d[:size] for d in data)) @ GRID
    weight = infer(*data)
    now, flag, p, ref = f.fresh(seed, k, trained[0], params, n)
    mean = weight @ GRID
    post = b.advance(p, mean[flag])
    direct = sum(
        weight[flag, i, None] * b.advance(ref, np.full(len(p), r))
        for i, r in enumerate(GRID)
    )
    return b.a.report(
        seed,
        k,
        n,
        trained,
        now,
        post,
        direct,
        f.alternatives(other, p, flag),
        {"value": mean.tolist()},
    )


def batch(seed):
    trained = b.a.c.fit(seed)
    params = b.training(seed, trained[0])
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
