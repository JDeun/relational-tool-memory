"""Factor a conditional gated block by gap and complementary source expectations."""

import json

import rtm_repair_memodaydory_frostedelmgull as net
from rtm_repair_memodaydory_frostedelmgull import a, d

SEEDS = range(191101001, 191101005)


def trial(seed, k, trained, n=256):
    row = net.trial(seed, k, trained, n, True)
    assert row["scores"]["original"] == row["scores"]["memory"]
    return row


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
