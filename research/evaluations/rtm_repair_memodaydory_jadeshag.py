"""Replace a single emission in an exact three-state evidence ledger."""

import json
from fractions import Fraction as Q
from itertools import product

I = range(3)
P = [Q(1, 5), Q(1, 2), Q(4, 5)]
U = [[Q(1, 3)] * 3]


def factor(z):
    e = [p if z == 1 else 1 - p if z == -1 else Q(1) for p in P]
    return [[(Q(1, 12) + Q(3, 4) * (i == j)) * e[j] for j in I] for i in I]


def dot(a, b):
    return [
        [sum(v * w for v, w in zip(x, y, strict=True)) for y in zip(*b, strict=True)]
        for x in a
    ]


def norm(a):
    return [v / sum(a) for v in a]


def check(seq):
    a, b, c, d = map(factor, seq)
    w = [Q(0)] * 3
    for i, j, k, l in product(I, repeat=4):
        w[l] += sum(t[i] for t in a) * b[i][j] * c[j][k] * d[k][l] / 3
    z = U
    for m in (a, b, c, d):
        z = [norm(dot(z, m)[0])]
    left = dot(U, a)
    right = dot(c, d)
    state = norm(dot(dot(left, b), right)[0])
    assert norm(w) == state == z[0]
    for y in (0, -1, 1, seq[1]):
        modified = norm(dot(dot(left, factor(y)), right)[0])
        assert modified == norm(dot(dot(dot(dot(U, a), factor(y)), c), d)[0])
    assert modified == state
    return state


def study():
    v = {s: check(s) for s in product((-1, 0, 1), repeat=4)}
    return [len(v), *[v[(1, t, -1, -1)] for t in (1, -1, 0)]]


if __name__ == "__main__":
    print(json.dumps(study(), default=str))
