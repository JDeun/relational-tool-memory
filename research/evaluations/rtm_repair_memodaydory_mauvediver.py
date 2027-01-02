"""Two devices: exact value of information and a decision threshold."""

import json
import math
import random
from fractions import Fraction as Q
from itertools import product

SEEDS = range(102901001, 102901009)
SIGNS = (-1, 1)


def prob(u, v, p):
    return p if u == v else 1 - p


def one(local, q, p=Q(4, 5), a=Q(3, 4), b=Q(7, 8), r=Q(3, 4)):
    # Condition on both observed products +1 by sign symmetry.
    now = future = Q(0)
    info = 0.0
    for u in (-1, 0, 1):
        cur = [Q(0), Q(0)]
        nxt = [[Q(0), Q(0)] for _ in SIGNS]
        cause = [Q(0), Q(0)]
        for x, y, z in product(SIGNS, repeat=3):
            w = prob(x, y, r) * prob(x, z, r) / 2
            w *= p * prob(u, y if local else x, a if local else b) if u else 1 - p
            cur[y > 0] += w
            cause[x > 0] += w
            for v in SIGNS:
                nxt[v > 0][z > 0] += w * prob(v, z, q)
        now += max(cur)
        future += sum(map(max, nxt))
        info += sum(float(v) * math.log2(2 * v / sum(cause)) for v in cause if v)

    def chain(x, y):
        return x * y + (1 - x) * (1 - y)

    match = chain(a, r) if local else b
    assert now == p * (a if local else chain(b, r)) + (1 - p) / 2
    assert future == p * max(q, chain(match, r)) + (1 - p) * q
    return now, future, info


def compare(q):
    c, f, i = one(True, q)
    d, g, j = one(False, q)
    assert c > d and i < j
    return [str(t) for t in (q, c, d, f, g)] + [
        str((c - d) / (g - f)) if g > f else None,
        i,
        j,
    ]


def trial(seed):
    rng = random.Random(seed)
    params = [Q(rng.randint(8, 16), 16) for _ in range(5)]
    a, b = (one(local, *params) for local in (True, False))
    return [str(a[0] - b[0]), str(a[1] - b[1]), a[2] - b[2]]


def study(seeds=SEEDS):
    return {
        "cases": [compare(Q(9, 16)), compare(Q(3, 4))],
        "checks": [trial(s) for s in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
