"""Enumerate adaptive paired versus fresh measurements at a common cost."""

import json
from fractions import Fraction as Q
from itertools import product

BITS = tuple(product(range(2), repeat=2))
T = (Q(1, 10), Q(9, 10))
P = Q(3, 5)


def bit(x, p):
    return p if x else 1 - p


def prob(p, t, u, v):
    return bit(u, p) * bit(v, t if u else Q(1, 2))


def sensor(a, y, x):
    return bit(y, ((Q(1, 10), Q(4, 5)), (Q(1, 10), Q(7, 10)))[a][x])


def channels(t):
    return {
        (a, b): sum(
            prob(P, t, u, v) * sensor(0, a, u) * sensor(1, b, v) for u, v in BITS
        )
        for a, b in BITS
    }


def future(t):
    return {(v, u ^ v): prob(P, t, u, v) for u, v in BITS}


def evaluate(first, r0, r1):
    def branch(t, i, j):
        m = channels(t)
        route = (r0, r1)[i]
        if route == "pair":
            return m[(i, j) if first == 0 else (j, i)]
        return sum(w for x, w in m.items() if x[first] == i) * sum(
            w for x, w in m.items() if x[int(route == "B")] == j
        )

    parts = []
    for i, j in BITS:
        mass = [branch(t, i, j) / 2 for t in T]
        dist = {
            k: sum(p * future(t)[k] for p, t in zip(mass, T, strict=True)) for k in BITS
        }
        singles = [
            max(sum(w for x, w in dist.items() if x[c] == v) for v in range(2))
            for c in range(2)
        ]
        parts.append([*singles, max(dist.values()), max(mass), sum(mass)])
    result = [sum(row) for row in zip(*parts, strict=True)]
    assert result.pop() == 1
    return result


def study():
    return {
        f"{i}/{j}/{k}": evaluate(int(i == "B"), j, k)
        for i in "AB"
        for j, k in product(("A", "B", "pair"), repeat=2)
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
