"""Stress a complementary probe when two bits interact."""

import json

import rtm_repair_memodaydory_greyforestchat as e
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(199501001, 199501005)


def trial(seed, k, trained, n=256):
    return e.study_one(seed, k, trained, n, lambda z, i, p: e.prepare(z, i, p, 4), 1.0)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
