"""Check neutral regime and abstention control with a fixed panel."""

import json

import rtm_repair_memodaydory_junehillchat as e
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(197301001, 197301005)


def trial(seed, k, trained, n=256):
    return e.run(seed, k, trained, n, 0.5, 0.5)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
