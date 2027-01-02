"""Raw chronological evidence under an execution jump or a sensor jump."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product

S = (1, -1)
PAIRS = tuple(product(S, repeat=2))
TAU = (3, 4, 5)
Z = 2 * 4**6 * 8**6


@cache
def chain(r, tau, source=True, initial=1):
    # Work in absolute coordinates. Return mass indexed by the future X*F.
    f = initial
    w = (1, 1)
    for t, o in enumerate(r, 1):
        if t == tau and not source:
            f = -f
        if t > 1:
            u, v = w
            w = (7 * u + v, u + 7 * v)
            if t == tau and source:
                w = w[::-1]
        w = tuple(x * (3 if f * s == o else 1) for x, s in zip(w, S, strict=True))
    a, b = w
    y = (7 * a + b, a + 7 * b)
    return y if f > 0 else y[::-1]


def joint(a, b):
    return tuple(x * y for x in a for y in b)


def plus(rows):
    return tuple(sum(x) for x in zip(*rows, strict=True))


def mass(events, t):
    a, b = zip(*events, strict=True)
    return joint(chain(a, t), chain(b, t))


def metrics(t):
    a, b, c, d = t
    return max(a + b, c + d) + max(a + c, b + d), max(t)


def accumulate(key, groups):
    single = pair = when = 0
    for blocks in groups.values():
        columns = [plus(col) for col in zip(*blocks, strict=True)]
        when += max(sum(z) for z in columns)
        x, y = metrics(plus(columns))
        single += x
        pair += y
    den = 3 * Z**2
    return {
        "mode": key,
        "groups": len(groups),
        "time": Q(when, den),
        "individual": Q(single, 2 * den),
        "pair": Q(pair, den),
    }


def study():
    checks = 0
    for t in TAU:
        assert sum(sum(chain(r, t)) for r in product(S, repeat=6)) == Z
        for r in product(S, repeat=6):
            for s, f in product((True, False), S):
                assert chain(r, t, s, f) == chain(r, t)
                checks += 1
    by = {
        "ordered": defaultdict(list),
        "bag": defaultdict(list),
        "last": defaultdict(list),
    }
    for log in product(PAIRS, repeat=6):
        pieces = [mass(log, t) for t in TAU]
        for k, v in zip(by, (log, tuple(sorted(log)), log[-1]), strict=True):
            by[k][v].append(pieces)
    return {"checked": checks, "metrics": [accumulate(k, v) for k, v in by.items()]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
