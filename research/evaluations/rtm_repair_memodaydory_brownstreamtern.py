"""Fit the full composite likelihood when transmission and response errors co-vary."""

import json

import numpy as np
import rtm_repair_memodaydory_firharborlark as base
from rtm_repair_memodaydory_firharborlark import a, d

SEEDS = range(189501001, 189501005)


def restrict(local, coef):
    design = np.stack([coef.ravel(), coef[::-1].ravel()], 1)
    x, y = np.linalg.lstsq(design, local.ravel(), rcond=None)[0]
    p, q = np.clip([x + y, x - y], -0.995, 0.995)
    return coef * ((p + q) / 2) + coef[::-1] * ((p - q) / 2)


def models(seed, k, trained, slope, corr):
    vals = base.models(seed, k, trained, slope, corr)
    vals["product"] = restrict(vals["memory"], trained[0])
    return vals


def trial(seed, k, trained, n=256):
    return base.trial(seed, k, trained, n, slope=0.42, corr=0.90, learn=models)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
