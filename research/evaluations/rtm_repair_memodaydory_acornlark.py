"""Recover a shared first-stage prediction and branch-dependent second moments."""

import functools
import json
import operator
from fractions import Fraction as Q
from itertools import product

Y = (-1, 0, 1)


def support(wire):
    raw = []
    for i, bits in enumerate(product((-1, 1), repeat=4)):
        weight = 2 + ((wire + 2) * i**2 + 7 * i) % 23
        u = bits[0] * Q(wire + 1, 5)
        v = [bits[j + 1] * Q(j + 1, 4) for j in range(3)]
        target = [
            Q(bits[k % 4], 2) + Q(bits[k // 4] * bits[(k + 2) % 4], 5)
            for k in range(12)
        ]
        raw.append((weight, u, v, target))
    total = sum(row[0] for row in raw)
    return [(Q(w, total), u, v, target) for w, u, v, target in raw]


def solve(left, mid, right):
    # Endpoint means L,R and the mean at zero determine the ratio parameter.
    j = next(k for k in range(12) if left[k] != right[k])
    d = (2 * mid[j] - left[j] - right[j]) / (right[j] - left[j])
    return [(1 + d) * r - b for r, b in zip(right, mid, strict=True)] + [d]


def audit(wire):
    rows = support(wire)

    def sumrow(fun):
        return [
            sum(p * fun(u, v) * val[k] for p, u, v, val in rows) for k in range(12)
        ] + [sum(p * fun(u, v) for p, u, v, val in rows)]

    base = sumrow(lambda u, v: 1)
    first = sumrow(lambda u, v: u)
    extra = {y: sumrow(lambda u, v, b=y: (1 + b * u) * v[b + 1]) for y in Y}
    stored = base[:-1] + first + functools.reduce(operator.iadd, extra.values(), [])
    grid = {}
    for y, z in product(Y, repeat=2):
        direct = sumrow(lambda u, v, k=y, l=z: (1 + k * u) * (1 + l * v[k + 1]))
        assert direct == [base[i] + y * first[i] + z * extra[y][i] for i in range(13)]
        grid[y, z] = [v / direct[-1] for v in direct[:-1]]
    recovered = grid[0, 0] + solve(*(grid[y, 0] for y in Y))
    for y in Y:
        recovered.extend(
            v * (1 + y * first[-1]) for v in solve(*(grid[y, z] for z in Y))
        )
    assert stored == recovered
    return [len(stored), len(grid), len(grid) * 12]


def study():
    return [audit(i) for i in range(3)]


if __name__ == "__main__":
    print(json.dumps(study()))
