"""Exact scan across all 36 suffixes, with no known null event rate."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb

LEVEL = Q(1, 20)


@cache
def tail(n, m, length, b):
    return Q(
        sum(comb(m, j) * comb(n - m, length - j) for j in range(b, length + 1)),
        comb(n, length),
    )


def path(k, y):
    return tuple(
        min(
            tail(12 + t, k + sum(y[:t]), length, sum(y[t - length : t]))
            for length in range(1, t + 1)
        )
        for t in range(1, len(y) + 1)
    )


@cache
def paths():
    return [(k, y, path(k, y)) for k in range(13) for y in product((0, 1), repeat=8)]


def null(c):
    count = [0] * 21
    for k, y, p in paths():
        if min(p) <= c:
            count[k + sum(y)] += comb(12, k)
    return [Q(v, comb(20, s)) for s, v in enumerate(count)]


@cache
def plan():
    values = sorted({min(v) for _, _, v in paths()})
    lo = -1
    hi = len(values)
    while lo + 1 < hi:
        j = (lo + hi) // 2
        if max(null(values[j])) <= LEVEL:
            lo = j
        else:
            hi = j
    assert 0 <= lo < hi < len(values)
    return {"plain": LEVEL, "bonf": LEVEL / 36, "exact": values[lo], "next": values[hi]}


def alarm(p, c):
    return next((t for t, q in enumerate(p, 1) if q <= c), 9)


def study():
    out = {}
    for name, c in plan().items():
        probs = null(c)
        out[name] = {
            "cut": str(c),
            "worst": str(max(probs)),
            "s": probs.index(max(probs)),
            "all": list(map(str, probs)),
            "ones": alarm(path(0, (1,) * 8), c),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
