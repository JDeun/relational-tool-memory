"""Marginalize a hidden change of sign using a uniform prior on reliability."""

import json
import math

import numpy as np
import rtm_repair_memodaydory_birchmoorauk as base
from rtm_repair_memodaydory_birchmoorauk import a, d

SEEDS = range(186901001, 186901005)


def posterior(bits, prior=0.30):
    m = bits.shape[1] - 4
    n = m + 4
    h = (bits[:, :m] > 0).sum(1)
    l = (bits[:, m:] > 0).sum(1)
    joint = h + l
    changed = m - h + l

    def term(z, p):
        return np.array([p / math.comb(n, int(t)) for t in z])

    x, y = term(joint, 1 - prior), term(changed, prior)
    return (x * (2 * joint - n) + y * (2 * changed - n)) / ((n + 2) * (x + y))


def trial(seed, k, trained, n=256):
    return base.trial(seed, k, trained, n, posterior)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
