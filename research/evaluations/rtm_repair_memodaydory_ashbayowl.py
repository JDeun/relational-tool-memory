"""Fuse the weights into an editable five-position layer."""

import json

import rtm_repair_memodaydory_hazelwindmartin as src

SEEDS = range(175501001, 175501005)


def compile_positions(parts, line):
    return src.c.mix(parts, line[0]), src.c.mix(parts, line[1])


def update(cache, o):
    return cache[0] + cache[1] * o[:, None]


def fuse(parts, line):
    cache = compile_positions(parts, line)
    return lambda o: update(cache, o)


def batch(seed):
    model = src.c.fit(seed)
    return [0, [src.trial(seed + 100 * k, k, model, fuse=fuse) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
