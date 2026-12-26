"""DAISY. Decide whether to ask for one verified sign before predicting parity."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb

SIGNS = (-1, 1)
STATES = tuple(product(SIGNS, repeat=2))
N = 8


def posterior(i, j, n, independent=False):
    if not (0 <= i <= n and 0 <= j <= n):
        raise ValueError("invalid totals")
    return tuple(
        (2 if independent else 2 + r * c)
        * 3 ** ((i if r == 1 else n - i) + (j if c == 1 else n - j))
        for r, c in STATES
    )


def branches(w, a):
    if not 0 <= a < 3:
        raise ValueError("invalid action")
    return tuple(
        tuple(
            sum(
                p
                for v, p in zip(STATES, w, strict=True)
                if (a == 0 or v[a - 1] == d) and v[0] * v[1] == y
            )
            for y in SIGNS
        )
        for d in (SIGNS if a else (0,))
    )


def choose(w):
    options = []
    for a in range(3):
        rows = branches(w, a)
        answers = [1 if plus > minus else -1 for minus, plus in rows]
        value = 16 * sum(max(row) for row in rows) - int(a > 0) * sum(w)
        options.append((value, [a, answers]))
    return max(options, key=lambda x: x[0])[1]


def grade(w, plan):
    a, ids = plan
    hits = sum(row[int(y == 1)] for row, y in zip(branches(w, a), ids, strict=True))
    return hits, int(a > 0) * sum(w)


def evaluate(n=N):
    mass = 0
    hits = [0, 0]
    calls = [0, 0]
    grid = []
    changed = 0
    for i in range(n + 1):
        row = []
        for j in range(n + 1):
            count = comb(n, i) * comb(n, j)
            w = posterior(i, j, n)
            mass += sum(w) * count
            plan = choose(w)
            alt = choose(posterior(i, j, n, True))
            row.append(plan)
            changed += plan != alt
            for k, p in enumerate((plan, alt)):
                h, c = grade(w, p)
                hits[k] += h * count
                calls[k] += c * count
        grid.append(row)
    if mass != 8 * 4 ** (2 * n):
        raise ArithmeticError("lost probability")

    def metrics(k):
        a, b = Q(hits[k], mass), Q(calls[k], mass)
        return {"hit": a, "call": b, "net": a - b / 16}

    return {"grid": grid, "changed": changed, "independent": metrics(1), **metrics(0)}


if __name__ == "__main__":
    print(json.dumps(evaluate(), default=str, sort_keys=True, separators=(",", ":")))
