"""CEDAR. Risk of estimating a new source mixture with a learned control port.

Conditional on the two FIR rates, independent controls have binomial counts.
A broadcast of one observation gives only counts 0 and n. The clipped point
estimator depends on k/n, so collapsing the aliases to a single original
does not change any point error: k/n is identically 0 or 1 before and after.
It corrects the number of independent observations. In particular the
variance of the observed positive fraction is p(1-p), not p(1-p)/n.
No rate or source frequency from the new deployment enters the estimator.
"""

import json
import sys
from fractions import Fraction as F
from math import comb
from pathlib import Path

HALF = F(1, 2)
N = 15
LEVELS = (F(1, 8), HALF, F(7, 8))


def estimate(rates, k, n):
    lo, hi = map(F, rates)
    if not 0 <= min(lo, hi) <= max(lo, hi) <= 1 or n < 1 or not 0 <= k <= n:
        raise ValueError("invalid rates or count")
    if hi == lo:
        return HALF, False
    value = (F(k, n) - lo) / (hi - lo)
    clipped = min(F(1), max(F(0), value))
    return clipped, value != clipped


def law(p, n, shared):
    if n < 1 or not 0 <= p <= 1:
        raise ValueError("invalid response law")
    if shared:
        return {0: 1 - p, n: p}
    return {k: comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)}


def risk(q, rows):
    """Rows are (estimate, clipped, probability). A neutral truth has no side."""
    if sum(m for _, _, m in rows) != 1:
        raise ArithmeticError("missing calibration mass")
    below = sum((m for v, _, m in rows if v < HALF), F(0))
    above = sum((m for v, _, m in rows if v > HALF), F(0))
    neutral = 1 - above - below
    wrong = above if q < HALF else below if q > HALF else None
    return {
        "mean": sum(v * m for v, _, m in rows),
        "mae": sum(abs(v - q) * m for v, _, m in rows),
        "mse": sum((v - q) ** 2 * m for v, _, m in rows),
        "below": below,
        "above": above,
        "neutral": neutral,
        "wrong_side": wrong,
        "wrong_random_tie": None if wrong is None else wrong + neutral / 2,
        "endpoint": sum((m for v, _, m in rows if v in (0, 1)), F(0)),
        "clipped": sum((m for _, clip, m in rows if clip), F(0)),
    }


def condition(rates, q, n=N):
    lo, hi = map(F, rates)
    p = (1 - q) * lo + q * hi
    result = {"positive": p, "fixed": risk(q, [(HALF, False, F(1))])}
    for name, size, shared in (
        ("independent", n, False),
        ("copies", n, True),
        ("dedup", 1, False),
    ):
        counts = law(p, size, shared)
        rows = [(*estimate((lo, hi), k, size), mass) for k, mass in counts.items()]
        stats = risk(q, rows)
        variance = sum(m * (F(k, size) - p) ** 2 for k, m in counts.items())
        unique = 1 if shared else size
        if variance != p * (1 - p) / unique:
            raise ArithmeticError("incorrect dependence")
        result[name] = {**stats, "unique": unique, "fraction_variance": variance}
    if result["copies"] != result["dedup"]:
        raise ArithmeticError("an alias changed the observed fraction")
    return result


def audit(device):
    j = device["port"]
    rates = [tuple(map(F, pair)) for pair in device["rates"]]
    if len(rates) != 4 or j != max(
        range(4), key=lambda i: abs(rates[i][1] - rates[i][0])
    ):
        raise ValueError("unexpected control port")
    pair = rates[j]
    return {
        "seed": device["seed"],
        "port": j,
        "rates": pair,
        "n": N,
        "estimates": [estimate(pair, k, N)[0] for k in range(N + 1)],
        "conditions": {str(q): condition(pair, q) for q in LEVELS},
    }


if __name__ == "__main__":
    devices = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps([audit(d) for d in devices], default=str, sort_keys=True))
