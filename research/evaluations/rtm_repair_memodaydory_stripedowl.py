"""A sign certificate for the final polarity of a verified executor."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_rosefinchblue as m


def decide(seq):
    u, v = 1, 0
    for j, r in enumerate(reversed(seq), 1):
        u, v = 12 * u + 4 * r * v, 3 * r * u + 16 * v
        if abs(v) > abs(u):
            return (1 if v > 0 else -1), j
    return (1 if v >= 0 else -1), len(seq)


def trial(n):
    lens = [0] * n
    hit = last = ties = 0
    for row in product(m.SIGNS, repeat=n):
        a, b, _, _ = m.follow(row, (1, 1, 0, 0))
        d = a - b
        z = a + b
        pred, k = decide(row)
        assert pred == (1 if d >= 0 else -1)
        lens[k - 1] += z
        hit += 2 * z + abs(d)
        last += 2 * z + d * row[-1]
        ties += int(not d)
    total = 2 * 512**n
    assert sum(lens) == total
    return {
        "n": n,
        "mean": Q(sum(i * z for i, z in enumerate(lens, 1)), total),
        "worst": max(i for i, z in enumerate(lens, 1) if z),
        "ties": ties,
        "hit": Q(hit, 4 * total),
        "last": Q(last, 4 * total),
        "lengths": lens,
    }


if __name__ == "__main__":
    print(json.dumps([trial(n) for n in range(1, 15)], default=str, sort_keys=True))
