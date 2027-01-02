"""Stop a target probe with prespecified error spending."""

import json

import rtm_repair_memodaydory_dawnwillowgull as b
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(198901001, 198901005)


def trial(seed, k, trained, n=256):
    return b.w.run(seed, k, trained, n, lambda z, i: b.compare(z, i, True))


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
