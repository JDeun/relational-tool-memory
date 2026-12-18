"""Exact lower and upper witnesses for a three-trial separable robust objective."""

from fractions import Fraction

import numpy as np


def choose(row):
    # c + b0*u + b1*v - a0*u^2 - a1*v^2
    size = len(row) // 2

    def peak(slope, curve):
        if curve == 0:
            return int(slope > 0)
        return min(1, max(0, slope / (2 * curve)))

    return tuple(peak(row[j], row[j + size]) for j in range(1, size + 1))


def evaluate(row, point):
    result = row[0]
    for j, x in enumerate(point, 1):
        result += (row[j] - row[j + len(point)] * x) * x
    return result


def search(rows):
    # Minimize the maximum weighted quadratic over the two-simplex.
    # Search only proposes witnesses. No convergence assumption is needed.
    def inner(x):
        low, high = 0.0, 1.0 - x
        for _ in range(56):
            y = (low + high) / 2
            point = choose(x * rows[0] + y * rows[1] + (1 - x - y) * rows[2])
            if evaluate(rows[1], point) > evaluate(rows[2], point):
                high = y
            else:
                low = y
        return y, point

    lo, hi = 0.0, 1.0
    for _ in range(56):
        x = (lo + hi) / 2
        y, point = inner(x)
        # When the inner optimum lies on an edge, compare against
        # the active (smaller) value, not an unused trial.
        others = min(evaluate(rows[i], point) for i in (1, 2))
        if evaluate(rows[0], point) > others:
            hi = x
        else:
            lo = x
    return x, y


def exact(rows, weights):
    assert len(rows) == len(weights) == 3 and min(weights) >= 0 and sum(weights) == 1
    assert all(min(row[1 + len(row) // 2 :]) >= 0 for row in rows)
    weighted = [
        sum(x * w for x, w in zip(column, weights, strict=True))
        for column in zip(*rows, strict=True)
    ]
    point = choose(weighted)
    upper = evaluate(weighted, point)
    lower = min(evaluate(row, point) for row in rows)
    assert lower <= upper
    return point, lower, upper


def certificate(rows):
    assert rows.ndim == 2 and rows.shape[0] == 3 and rows.shape[1] in (5, 9, 17)
    assert np.isfinite(rows).all() and rows[:, 1 + rows.shape[1] // 2 :].min() >= 0
    x, y = map(Fraction, search(rows))
    # Rounded subtraction in the search can put y one ulp outside the simplex.
    assert 0 <= x <= 1 and 0 <= y <= 1 and x + y <= 1 + Fraction(1, 2**52)
    y = min(y, 1 - x)
    weights = [x, y, 1 - x - y]
    point, lower, upper = exact([list(map(Fraction, r)) for r in rows], weights)
    return {
        "coefficients": rows.tolist(),
        "weights": list(map(str, weights)),
        "rates": list(map(str, point)),
        "bounds": [str(lower), str(upper)],
        "lower": float(lower),
        "upper": float(upper),
        "excluded": bool(upper <= 0),
    }
