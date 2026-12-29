"""Acquire the most informative remaining local comparison."""

import json

import numpy as np
import rtm_repair_memodaydory_dovefieldrail as prev
from rtm_repair_memodaydory_dovefieldrail import a, cal, d, kernel, value

SEEDS = range(192301001, 192301005)


def best(p, l, remain):
    q = p * l[:, 0] + (1 - p) * l[:, 1]
    gain = (q * ((p * l[:, 0] / q - p) ** 2)).sum(1)
    return int(np.argmax(np.where(remain, gain, -1.0)))


def stop(panels, trained, fee=0.001):
    local = panels[-1]
    models = [cal.estimate(z, trained) for z in panels[:2]]
    hist, loc, w, v = local
    like = kernel(hist, loc, models, trained[0][:, 0])
    p = 0.5
    used = 0

    remain = np.ones(len(hist), bool)
    while remain.any():
        j = best(p, like, remain)
        gain, post = value(p, like[j])
        if gain <= fee:
            break
        remain[j] = False
        p = post[2 * int(w[j] < 0) + int(v[j] < 0)]
        used += 1
    return p * models[0] + (1 - p) * models[1], used, p


def trial(seed, k, trained, n=256):
    return prev.trial(seed, k, trained, n, choose=stop)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
