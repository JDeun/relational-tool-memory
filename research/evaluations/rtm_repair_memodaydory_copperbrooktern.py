"""Check the tail again after the second gate for undecided pairs."""

import json

import rtm_repair_memodaydory_duskharborjay as sparse
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(195501001, 195501005)


def trial(seed, k, trained, n=256):
    return sparse.trial(seed, k, trained, n, second=True)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
