"""Group the timing policy by public tool belief and response sensitivity."""

import json

import numpy as np
import rtm_repair_memodaydory_chestnutrail as policy
from rtm_repair_memodaydory_chestnutrail import a, d, e

SEEDS = range(187901001, 187901005)


def group(st):
    _w, u, _p, (m, P, Q), q = st
    j = q, np.arange(len(u))
    return 2 * (u >= 0.75).astype(int) + (abs(Q[j] - m * P[j]) >= 0.25)


def calibrate(seed, k, trained, n=512):
    return policy.calibrate(seed, k, trained, n, group)


def decide(st, safe, params, rate, fail, cost):
    x, y = np.asarray(params)[group(st)].T
    return np.where(safe, policy.optimize(x, y, rate, fail, cost), 2)


def trial(seed, k, trained, n=256):
    return e.trial(seed, k, trained, n, calibrate, decide)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
