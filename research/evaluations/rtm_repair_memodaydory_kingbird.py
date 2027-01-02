"""KINGBIRD. Affine dimension of all next report distributions."""

import json
from fractions import Fraction as Q
from itertools import combinations, product

EDGES = list(combinations(range(4), 2))
RATES = {
    "none": (0, 0),
    "shared": (5, 0),
    "copied": (0, 5),
    "mixed": (3, 3),
    "weak": (1, 0),
    "global": (4, 0),
    "double": (4, 0),
    "blind": (0, 0),
}
Y = list(product((-1, 1), repeat=4))
D = [(g, a, b, a if g == 1 else b) for g, a, b in product((-1, 1), repeat=3)]


def rank(mat):
    rows = [list(map(Q, row)) for row in mat]
    r = 0
    for j in range(len(rows[0])):
        i = next((i for i in range(r, len(rows)) if rows[i][j]), None)
        if i is None:
            continue
        rows[r], rows[i] = rows[i], rows[r]
        pivot = rows[r][j]
        rows[r] = [x / pivot for x in rows[r]]
        for i in range(r + 1, len(rows)):
            f = rows[i][j]
            if f:
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[r], strict=True)]
        r += 1
    return r


def prob(d, y, edge, mode):
    if mode == "blind":
        return Q(1, 16)
    e = [a * b for a, b in zip(d, y, strict=True)]
    p = [Q(2 + v, 4) for v in e]
    i, j = edge
    k, l = sorted(set(range(4)) - set(edge))
    s, c = (Q(x, 8) for x in RATES[mode])

    def block(i, j):
        return p[i] * ((1 - s - c) * p[j] + s * (e[i] == e[j]) + c * (y[i] == y[j]))

    if mode == "global":
        return (1 - s) * p[0] * p[1] * p[2] * p[3] + s * p[0] * (len(set(e)) == 1)
    return block(i, j) * (block(k, l) if mode == "double" else p[k] * p[l])


def experiment(edge, mode):
    mat = [[prob(d, y, edge, mode) for y in Y] for d in D]
    assert all(sum(row) == 1 for row in mat)
    diff = [[a - b for a, b in zip(row, mat[0], strict=True)] for row in mat[1:]]
    r = rank(mat)
    assert rank(diff) == r - 1
    return r


def study():
    return {m: [experiment(e, m) for e in EDGES] for m in RATES}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
