"""LANTHANUM. Exact joint and marginal decisions under a shared instrument."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb

SIGNS = (-1, 1)
WORLDS = tuple(product(SIGNS, repeat=3))
SUMS = (-4, -2, 0, 2, 4)
GRID = tuple(product(SUMS, SUMS, (-2, -1, 1, 2)))
PRIORS = (Q(1, 2), Q(3, 4), Q(1, 4))
CHANNEL = (1 - 2 * Q(1, 8)) * (1 - 2 * Q(1, 12))


def targets(world):
    a, b, w = world
    return a, b, a * b, w


ANSWERS = tuple(map(targets, WORLDS))


def sign(x):
    return 1 if x >= 0 else -1


def factor(row):
    x, y, h = map(sign, row)
    return x * h, y * h, x * y, h


@cache
def vote(total, axis, match):
    positive = (1 + axis * CHANNEL * (2 * match - 1)) / 2
    n = (total + 4) // 2
    return comb(4, n) * positive**n * (1 - positive) ** (4 - n)


@cache
def reference(h, w):
    # |h|=1 iff the first two measurements disagreed and the third settled it.
    p = (1 + sign(h) * w * CHANNEL) / 2
    return p * p if abs(h) == 2 else 2 * p * (1 - p) * p


def panel(p):
    p = Q(p)
    if not 0 <= p <= 1:
        raise ValueError("invalid prior")
    rows = []
    for x, y, h in GRID:
        mass = []
        for a, b, w in WORLDS:
            prior = (p if a == b else 1 - p) / 4
            mass.append(
                prior
                * vote(x, a * w, Q(4, 5))
                * vote(y, b * w, Q(7, 10))
                * reference(h, w)
            )
        rows.append(mass)
    if sum(map(sum, rows)) != 1:
        raise ArithmeticError("mass")
    return rows


def options(row, mass):
    total = sum(mass)
    margins = tuple(
        sum(m * y for m, y in zip(mass, column, strict=True))
        for column in zip(*ANSWERS, strict=True)
    )
    marginal = tuple(map(sign, margins))

    def objective(answer):
        return sum(x * y for x, y in zip(answer, margins, strict=True))

    best = max(mass)
    modes = [a for a, m in zip(ANSWERS, mass, strict=True) if m == best]
    joint = max(modes)
    consistent = max(ANSWERS, key=lambda a: (objective(a), a))
    if total <= 0:
        raise ArithmeticError("empty row")
    # Test co-optimality over *all* ties, not just the two lexical winners.
    incompatible = max(map(objective, modes)) < objective(marginal)
    return {
        "marginal": marginal,
        "joint": joint,
        "consistent": consistent,
        "factor": factor(row),
    }, incompatible


def score(rows, predictions):
    hits = [Q() for _ in range(4)]
    joint = contradiction = Q()
    for row, answers in zip(rows, predictions, strict=True):
        if answers[0] * answers[1] != answers[2]:
            contradiction += sum(row)
        for actual, m in zip(ANSWERS, row, strict=True):
            joint += m * (answers == actual)
            for i, (x, y) in enumerate(zip(answers, actual, strict=True)):
                hits[i] += m * (x == y)
    return {
        "hit": hits,
        "mean": sum(hits) / 4,
        "joint": joint,
        "contradiction": contradiction,
    }


def study(p):
    rows = panel(p)
    pairs = [options(x, m) for x, m in zip(GRID, rows, strict=True)]
    baseline = [options(x, m)[0] for x, m in zip(GRID, panel(PRIORS[0]), strict=True)]
    methods = {
        k: score(rows, [choices[k] for choices, _ in pairs]) for k in baseline[0]
    }
    frozen = {k: score(rows, [choices[k] for choices in baseline]) for k in baseline[0]}
    incompatible = sum(
        (sum(mass) for (_, bad), mass in zip(pairs, rows, strict=True) if bad), Q()
    )
    if any(
        d["mean"] > methods["marginal"]["mean"]
        or d["joint"] > methods["joint"]["joint"]
        for d in (*methods.values(), *frozen.values())
    ):
        raise ArithmeticError("optimum")
    return {
        "p": p,
        "methods": methods,
        "frozen": frozen,
        "incompatible": incompatible,
        "incompatible_rows": sum(bad for _, bad in pairs),
        "rows": rows,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [study(p) for p in PRIORS], sort_keys=True, allow_nan=False, default=str
        )
    )
