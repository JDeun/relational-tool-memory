"""Adaptive two-read transcripts cannot distinguish all higher-order dependencies."""

import json
from collections import Counter
from itertools import combinations, pairwise, product

BITS = tuple(product(range(2), repeat=3))


def masses():
    for cuts in combinations(range(15), 7):
        chain = (-1, *cuts, 15)
        yield tuple(b - a - 1 for a, b in pairwise(chain))


def path(w, i, a, b):
    y = [0] * 4
    for t, v in zip(BITS, w, strict=True):
        y[2 * t[i] + t[(a, b)[t[i]]]] += v
    return tuple(y)


def data(w):
    return tuple(path(w, i, j, j) for i, j in combinations(range(3), 2))


def study():
    groups = Counter(data(w) for w in masses())
    p = tuple(sum(t) % 2 for t in BITS)
    q = tuple(1 - t for t in p)
    plans = [(i, a, b) for i, a, b in product(range(3), repeat=3) if i != a and i != b]
    assert all(path(p, *plan) == path(q, *plan) for plan in plans)
    assert all(p[i] + p[i + 1] == 1 and p[i] != q[i] for i in range(0, 8, 2))
    return {
        "plans": len(plans),
        "hist": dict(Counter(groups.values())),
        "total": groups.total(),
        "tables": len(groups),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
