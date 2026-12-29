"""Recheck a trigger after a reversal or a disappearance of its effect."""

import json

import rtm_repair_memodaydory_ashspringdove as i
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(197901001, 197901005)


def trial(seed, k, trained, n=256):
    return i.evaluate(seed, k, trained, n, "reversed" if seed % 2 else "constant")


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
