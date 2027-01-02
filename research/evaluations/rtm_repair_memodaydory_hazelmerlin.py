"""Exact accounting for a causal rank-one edit."""

import json
from fractions import Fraction as Q


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def read(x, q):
    return [dot(col, q) for col in zip(*x, strict=True)]


def add(x, k, v):
    return [
        [a + b * c for a, c in zip(row, v, strict=True)]
        for row, b in zip(x, k, strict=True)
    ]


def update(x, key, value, g):
    e = [g * (a - b) for a, b in zip(value, read(x, key), strict=True)]
    return add(x, key, e)


def project(x, u, a, q):
    c = dot(u, q) / dot(q, q) if dot(q, q) else Q(0)
    return add(x, q, [-c * v for v in a]), [
        t - c * s for t, s in zip(u, q, strict=True)
    ]


def study():
    x = [[Q(0)] * 2 for _ in range(2)]
    a = [2, -2]
    e, f = [Q(1), Q(0)], [Q(0), Q(1)]
    ordinary = update(x, e, [1, 2], 1)
    changed = update(x, e, [3, 0], 1)
    changed, u = project(changed, e, a, [1, 1])
    rows = []
    for j, q in enumerate(([1, 1], e)):
        assert changed == add(ordinary, u, a) and read(changed, q) == read(ordinary, q)
        rows.append([str(v) for v in read(changed, q) + u])
        if not j:

            def step(z):
                return update([[c / 2 for c in t] for t in z], f, [2, 2], Q(1, 2))

            ordinary = step(ordinary)
            changed = step(changed)
            u = [u[0] / 2, u[1] / 4]
            changed, u = project(changed, u, a, e)
    assert read(ordinary, f) != read(changed, f)
    return [*rows, [str(v) for v in read(changed, f)]]


if __name__ == "__main__":
    print(json.dumps(study()))
