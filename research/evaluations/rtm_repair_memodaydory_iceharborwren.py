"""Stress a past intervention under no effect or a change of regime."""

import json

import rtm_repair_memodaydory_tallgrassgull as b
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(196501001, 196501005)


def trial(seed, k, trained, n=256):
    return b.experiment(seed, k, trained, n, "constant" if seed % 2 else "reversed")


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
