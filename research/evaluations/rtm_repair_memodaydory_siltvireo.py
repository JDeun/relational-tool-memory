"""Correct the first response without changing the identity of the executed second probe."""

import json
from fractions import Fraction as Q
from itertools import product

Y = (-1, 0, 1)
S = (-1, 1)


def fixed(h, chosen):
    rows = []
    for x, l, m, r in product(S, repeat=4):
        t = h * r * Q(1 - x, 2)
        v = (l, m, r)[chosen + 1]
        rows.append((x, v, t))

    def moment(i, j, k):
        return sum(Q(x**i * v**j * t**k, 16) for x, v, t in rows)

    return [[moment(i, j, k) for i, j in product(range(2), repeat=2)] for k in (0, 1)]


def read(table, y, z):
    coeff = [1, z, y, y * z]
    d, n = [sum(t * u for t, u in zip(row, coeff, strict=True)) for row in table]
    return n / d


def study():
    grids = []
    edits = []
    for world in S:
        allpairs = {b: fixed(world, b) for b in Y}
        grids.append([read(allpairs[y], y, z) for y, z in product(Y, repeat=2)])
        edits.append([read(allpairs[1], r, 1) for r in (1, -1, 1, -1)])
    assert grids[0] == grids[1] == [0] * 9
    assert edits[0][1] == -1 and edits[1][1] == 1
    return {"table": grids, "edits": edits}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
