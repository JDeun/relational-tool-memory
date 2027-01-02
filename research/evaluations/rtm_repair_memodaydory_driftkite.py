"""Exact sign beliefs and a positivity test for the degree-two approximation."""

import json
from fractions import Fraction as Q
from itertools import combinations, product
from math import prod

SIG = (-1, 1)


def examples(a):
    p = list(product(SIG, repeat=2))
    x = [(u, a * u) for u, v in p]
    t = [(u, v, a * u * v) for u, v in p]
    for row in (x, t):
        for degree in range(1, len(row[0])):
            for ids in combinations(range(len(row[0])), degree):
                assert sum(prod(r[i] for i in ids) for r in row) == 0

    def posterior(row, k):
        mass = [prod(1 + Q(1, 2) * z for z in r[:k]) for r in row]
        return sum(m for r, m in zip(row, mass, strict=True) if r[-1] > 0) / sum(mass)

    return [posterior(x, 1), posterior(t, 2)]


def lookup(v, r, order=4):
    return (
        sum(r**k * prod(s) for k in range(order + 1) for s in combinations(v, k)) / 16
    )


def study():
    rows = list(product((-1, 0, 1), repeat=4))
    worst = []
    for i in range(21):
        rho = Q(i, 20)
        low = min(lookup(v, rho, 2) for v in rows)
        assert (low < 0) == (rho > Q(1, 2))
        worst.append(low)
    v = (1, -1, -1, -1)
    return {
        "post": [examples(z) for z in SIG],
        "low": worst,
        "example": [lookup(v, Q(3, 5), n) for n in (2, 4)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
