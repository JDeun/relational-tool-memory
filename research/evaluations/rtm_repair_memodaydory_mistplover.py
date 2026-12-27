"""Exact distinguishable partner states for prediction and later revision."""

import json
from fractions import Fraction as Q
from functools import cache

WORLDS = (
    ((24, 24), (24, 24), (3, 2, 1)),
    ((30, 12), (31, 30), (1, 1, 1)),
    ((31, 30), (30, 12), (1, 1, 1)),
    ((28, 16), (30, 24), (1, 2, 3)),
)
R = range(64)
TOTAL = 2 * 64**11 * 32


def chain(i, v, e, t):
    a = b = 1
    for j in range(1, 7):
        if j > 1:
            d = -v if t == j else v
            a, b = (32 + d) * a + (32 - d) * b, (32 - d) * a + (32 + d) * b
        s = -e if i & (1 << (6 - j)) else e
        a *= 32 + s
        b *= 32 - s
    return (a + b) * 32, (a - b) * v


@cache
def factors(ve):
    f = [[chain(i, *ve, t) for t in (3, 4, 5)] for i in R]
    for k in range(3):
        assert sum(r[k][0] for r in f) == TOTAL
        assert sum(r[k][1] for r in f) == 0
    return f


def cell(row, col, w):
    z = a = b = 0
    for (l, m), (p, q), u in zip(row, col, w, strict=True):
        z += l * p * u
        a += m * p * u
        b += l * q * u
    return z, a, b


def matrix(law):
    x, y, w = law
    return [[cell(r, c, w) for c in factors(y)] for r in factors(x)]


def label(v, k):
    z, a, b = v
    if k == "probability":
        return Q(2 * z + a, 4 * z)
    if k == "both":
        return (a >= 0, b >= 0)
    return a >= 0


TASKS = ("first", "probability", "both")


def counts(m, k):
    cols = [tuple(label(r[j], k) for r in m) for j in R]
    if k != "both":
        assert cols == cols[::-1]
    keys = [cols.index(c) for c in cols]

    def groups(masks):
        size = len({tuple(keys[j ^ d] for d in masks) for j in R})
        return [size, (size - 1).bit_length()]

    return [groups([0]), groups([0, 1, 2, 4, 8, 16, 32]), groups(R)]


def study():
    out = []
    for law in WORLDS:
        m = matrix(law)
        assert sum(z for r in m for z, _, _ in r) == TOTAL**2 * sum(law[2])
        out.append({k: counts(m, k) for k in TASKS})
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
