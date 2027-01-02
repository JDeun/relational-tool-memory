"""Allow four adaptive checks with a cost for general errors."""

import json

import rtm_repair_memodaydory_mistymeadowtern as decision
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(194501001, 194501005)


def trial(seed, k, trained, n=256):
    return decision.trial(seed, k, trained, n, budget=4, cost=0.05)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
