"""ANTTHRUSH. Identify a fixed relation from pairs or their two marginal counts."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb

SIGNS = (1, -1)
ERROR = Q(1, 8)
SIZES = (0, 1, 2, 4, 8, 16, 32)
# Include both execution draws even when the first one serves both sensors.
DENOM = 4 * ERROR.denominator**2


def event(relation, shared):
    """Integer masses for the two observed positive indicators."""
    weights = Counter()
    for h, other, e, f in product(SIGNS, repeat=4):
        marker = relation * h * e
        witness = (h if shared else other) * f
        mass = Q(1, 4)
        for sign in (e, f):
            mass *= ERROR if sign < 0 else 1 - ERROR
        count = DENOM * mass
        assert count.denominator == 1
        weights[int(marker > 0), int(witness > 0)] += count.numerator
    assert sum(weights.values()) == DENOM
    return weights


def totals(n, weights):
    """Convolve the joint law before dropping IDs. Count every compatible order."""
    table = {(0, 0): 1}
    for _ in range(n):
        step = Counter()
        for (i, j), mass in table.items():
            for (a, b), weight in weights.items():
                step[i + a, j + b] += mass * weight
        table = step
    assert sum(table.values()) == DENOM**n
    return table


def linked(n, weights):
    """Agreements are sufficient: within each parity both outcomes are equiprobable."""
    assert weights[0, 0] == weights[1, 1] and weights[1, 0] == weights[0, 1]
    same = weights[0, 0] + weights[1, 1]
    opposite = DENOM - same
    return {k: comb(n, k) * same**k * opposite ** (n - k) for k in range(n + 1)}


def accuracy(positive, negative):
    """Equal prior Bayes accuracy, including half credit in tied cells."""
    assert positive.keys() == negative.keys()
    denominator = sum(positive.values())
    assert denominator == sum(negative.values())
    return Q(sum(max(positive[k], negative[k]) for k in positive), 2 * denominator)


def covariance(table):
    den = sum(table.values())
    a = sum(i * w for (i, _), w in table.items())
    b = sum(j * w for (_, j), w in table.items())
    ab = sum(i * j * w for (i, j), w in table.items())
    return Q(ab, den) - Q(a * b, den**2)


def compare(n):
    shared = [event(r, True) for r in SIGNS]
    separate = [event(r, False) for r in SIGNS]
    # Independent histories factor even when all raw signs remain visible.
    assert separate[0] == separate[1]
    full = accuracy(*(linked(n, law) for law in shared))
    independent = accuracy(*(linked(n, law) for law in separate))
    pos, neg = (totals(n, law) for law in shared)
    counts = accuracy(pos, neg)
    cp, cn = covariance(pos), covariance(neg)
    assert cp == -cn == n * (1 - 2 * ERROR) ** 2 / 4
    assert full >= counts >= independent == Q(1, 2)
    return {
        "linked": full,
        "independent": independent,
        "counts": counts,
        "cov_positive": cp,
        "cov_negative": cn,
    }


def study():
    rows = {n: compare(n) for n in SIZES}
    losses = [n for n, row in rows.items() if row["linked"] > row["counts"]]
    return {
        "rows": rows,
        "first_loss": losses[0] if losses else None,
        "beats_independent": [
            n for n, row in rows.items() if row["counts"] > row["independent"]
        ],
        "covariance_info": [
            n for n, row in rows.items() if row["cov_positive"] != row["cov_negative"]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
