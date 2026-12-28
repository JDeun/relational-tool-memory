"""Exact ambiguity after a later, unrelated rule change."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations


def weights(n):
    for i, j, k in combinations(range(n + 3), 3):
        yield i, j - i - 1, k - j - 1, n + 2 - k


def measure(w, noise):
    m, t, c, d = w
    s = sum(w)
    a = (t + c) * (1 - 2 * noise) + s * noise
    b = (d + c) * (1 - 2 * noise) + s * noise
    ab = c * (1 - noise) ** 2 + (t + d) * noise * (1 - noise) + m * noise**2
    return a, b, ab


def count(n, e, later, joint):
    groups = defaultdict(list)
    for w in weights(n):
        if not later and w[-1]:
            continue
        groups[measure(w, e)[: 2 + joint]].append(w)
    rows = list(groups.values())
    largest = max(rows, key=len)
    return {
        "total": sum(map(len, rows)),
        "patterns": len(groups),
        "unique": sum(len(v) == 1 for v in rows),
        "largest": len(largest),
        "example": [largest[0], largest[-1]],
    }


def study():
    return {
        str(e): [count(16, e, l, k) for l in range(2) for k in range(2)]
        for e in (Q(1, 10), Q(1, 4), Q(1, 2))
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
