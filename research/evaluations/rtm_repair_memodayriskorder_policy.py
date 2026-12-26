"""R8760. Freeze priority classes and fractional inclusion counts within ties."""

from fractions import Fraction as F
from math import comb

import numpy as np
import rtm_repair_memodayriskorder_data as data


def risk(p):
    return (F(1, 2), (1 + 15 * p) / 17, F(1, 17))


def allocate(counts, tiers):
    left = 3
    picks = [F(0)] * 3
    for tier in tiers:
        n = sum(counts[j] for j in tier)
        k = min(n, left)
        if k:
            for j in tier:
                picks[j] = F(counts[j] * k, n)
            left -= k
    return picks


def report():
    # Group counts: disagreeing, changed agreements, stable agreements.
    counts = np.array(
        [(a + b, 4 - a, 4 - b) for a in range(5) for b in range(5)], dtype=np.int64
    )
    mass = [comb(4, k) * 8**k * 17 ** (4 - k) for k in range(5)]
    weights = np.outer(mass, mass).ravel()
    assert weights.sum() == 25**8
    ranked = [[0], [1], [2]]
    plans = [[], [[0, 1, 2]], [[0], [1, 2]], [[0, 1], [2]], ranked]
    x = np.empty((4, 3, 25, 6, 3, 2), dtype=np.int64)
    for a, p in enumerate(data.SWITCH):
        for b, q in enumerate(data.ERROR):
            selective = [tier for tier in ranked if risk(p)[tier[0]] > q]
            for k, row in enumerate(counts.tolist()):
                for m, tiers in enumerate([*plans, selective]):
                    picks = allocate(row, tiers)
                    assert sum(picks) <= 3 and all(
                        0 <= v <= n for v, n in zip(picks, row, strict=True)
                    )
                    x[a, b, k, m] = [(v.numerator, v.denominator) for v in picks]
    return {
        "run": 8760,
        "registration": data.REG,
        "sources": [],
        "arms": data.ARMS,
        "layout": "Exact numerator and denominator of expected tie allocation by conflict, changed agreement and stable agreement. Integer masses over 25^8.",
    }, {
        "switch": np.array(data.SWITCH, float),
        "error": np.array(data.ERROR, float),
        "counts": counts,
        "weights": weights,
        "allocation": x,
    }


if __name__ == "__main__":
    data.io.save(data.file(8760, "policy"), *report())
