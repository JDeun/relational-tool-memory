"""Failure of a product of three learned marginals when errors interact."""

import json
from fractions import Fraction as Q
from itertools import combinations
from math import log, prod

WEIGHTS = (1, 2, 3, 5, 7, 11, 13, 17)
S = sum(WEIGHTS)
SETS = {a: [i for i in range(8) if (i & a).bit_count() % 2] for a in range(1, 8)}
BASES = [(a, b, c) for a, b, c in combinations(range(1, 8), 3) if a ^ b ^ c]
SCORE = [m**m * (S - m) ** (S - m) for m in range(S + 1)]


def counts(w):
    return [0] + [sum(w[j] for j in ix) for ix in SETS.values()]


def choose(p):
    values = [SCORE[m] for m in p]
    u = [values[a] * values[b] * values[c] for a, b, c in BASES]
    m = max(u)
    return [q for q, v in zip(BASES, u, strict=True) if v == m]


def forecast(p, axes):
    return [prod(p[a] if j in SETS[a] else S - p[a] for a in axes) for j in range(8)]


def gap(w, t):
    return sum(
        max(w[i], w[i + 1]) - w[i + int(t[i + 1] > t[i])] for i in range(0, 8, 2)
    )


def errors(w, axes):
    t = forecast(counts(w), axes)
    assert sum(t) == S**3
    tv = Q(sum(abs(ti - S * S * wi) for ti, wi in zip(t, w, strict=True)), 2 * S**3)
    disagreement = sum(
        w[i] + w[i + 1]
        for i in range(0, 8, 2)
        if (w[i + 1] > w[i]) != (t[i + 1] > t[i])
    )
    return {
        "axes": axes,
        "tv": str(tv),
        "logloss": -sum(v * log(b / S**3) for v, b in zip(w, t, strict=True)) / S,
        "regret": str(Q(gap(w, t), S)),
        "disagree": str(Q(disagreement, S)),
    }


def study():
    rows = [errors(WEIGHTS, q) for q in BASES]
    return {
        "exact": sum(Q(r["tv"]) == 0 for r in rows),
        "best_tv": min(rows, key=lambda r: Q(r["tv"])),
        "best_log": [errors(WEIGHTS, q) for q in choose(counts(WEIGHTS))],
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
