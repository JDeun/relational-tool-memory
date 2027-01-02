"""Exact cost of ordering weighted binary reports."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations_with_replacement, permutations, product
from math import prod

GRID = [
    x[::-1]
    for x in combinations_with_replacement(range(1, 10), 4)
    if sum(x) in (10, 12)
]
PERM = list(permutations(range(4)))
EMPTY = (-1,) * 4


def done(w, x):
    lo = sum(a for a, v in zip(w, x, strict=True) if v == 1)
    hi = sum(a for a, v in zip(w, x, strict=True) if v != 0)
    return lo > 6 or hi <= 6


def reads(w, order, bits):
    x = list(EMPTY)
    for t, i in enumerate(order, 1):
        x[i] = bits[i]
        if done(w, x):
            assert (sum(a for a, v in zip(w, x, strict=True) if v == 1) > 6) == (
                sum(a * v for a, v in zip(w, bits, strict=True)) > 6
            )
            return t
    raise ValueError("undecided")


def policy(w, p):
    @cache
    def visit(x):
        if done(w, x):
            return Q(0)
        return 1 + min(
            sum(
                Q(t, 4) * visit(x[:i] + (b,) + x[i + 1 :])
                for b, t in enumerate((4 - p[i], p[i]))
            )
            for i, u in enumerate(x)
            if u < 0
        )

    return visit(EMPTY)


def study():
    cases = []
    for w in GRID:
        matrix = [
            [reads(w, order, b) for b in product((0, 1), repeat=4)] for order in PERM
        ]
        for p in [(2,) * 4, *product((1, 3), repeat=4)]:
            mass = [
                prod(t if bit else 4 - t for bit, t in zip(bits, p, strict=True))
                for bits in product((0, 1), repeat=4)
            ]
            cost = [
                Q(sum(v * a for v, a in zip(mass, counts, strict=True)), 256)
                for counts in matrix
            ]
            a, b, c = cost[0], min(cost), policy(w, p)
            assert a >= b >= c
            cases.append(
                {"w": w, "p": p, "greedy": str(a), "fixed": str(b), "optimal": str(c)}
            )
    return cases


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
