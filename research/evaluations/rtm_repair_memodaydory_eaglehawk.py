"""EAGLEHAWK. When do matching reports identify the cause of agreement?"""

import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import product


def channel(p, i):
    return p if i == 0 else (1 - p) / 7


def law(p, d, q=None):
    result = defaultdict(F)
    for r in range(8):
        for a in range(8):
            w = channel(p, a ^ r) / 8
            if q is None:
                result[(a, a, a)] += w
            else:
                for z in range(8):
                    result[(a, a, a, z)] += w * channel(q, z ^ r)
    assert (p == 1 or d == 1) and sum(result.values()) == 1
    return result


def stats(p, d, q):
    return d + (1 - d) * (p**3 + (1 - p) ** 3 / 49), p * q + (1 - p) * (1 - q) / 7


def inverse(s, t, q):
    if 8 * q == 1:
        return None, None
    p = (7 * t - (1 - q)) / (8 * q - 1)
    chance = p**3 + (1 - p) ** 3 / 49
    return p, None if p == 1 else (s - chance) / (1 - chance)


def study():
    q = F(13, 16)
    a = (F(5, 8), F(1))
    b = (F(1), F(1, 16))
    assert law(*a) == law(*b)
    x, y = law(*a, q), law(*b, q)
    tv = sum(abs(x[k] - y[k]) for k in x) / 2
    alt = stats(*a, q)[1]
    assert x == law(*b, alt)
    grid = [F(i, 16) for i in range(17)]
    exact = unique = 0
    seen = set()
    for p, d in product(grid, repeat=2):
        key = stats(p, d, q)
        seen.add(key)
        u, v = inverse(*key, q)
        assert u == p and (v == d if p != 1 else v is None)
        exact += int(v is not None)
        unique += int(u == p)
    return {
        "same": True,
        "tv": tv,
        "rates": [alt, q],
        "unknown_q": alt,
        "identified_p": unique,
        "identified_both": exact,
        "observables": len(seen),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
