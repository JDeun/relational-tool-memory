"""CLIFFCHAT. Minimum-variance disappearance estimates with a shared report."""

import json
from fractions import Fraction as Q
from itertools import product

STATES = (1, -1, 0)
PRIOR = (Q(3, 8), Q(3, 8), Q(1, 4))
TARGET = tuple(Q(c == 0) for c in STATES)
OUTCOMES = tuple(product((1, -1), repeat=2))
RATES = (Q(0), Q(1, 2), Q(7, 8), Q(1))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def law(c, rate):
    """A copied event preserves the first sign. Fresh measurements use independent errors."""

    def marginal(x):
        return Q(2 + x * c, 4)

    return tuple(
        marginal(x) * (rate * (x == y) + (1 - rate) * marginal(y)) for x, y in OUTCOMES
    )


def solve(matrix, rhs):
    """Small nonsingular rational system."""
    n = len(rhs)
    rows = [[Q(x) for x in (*row, b)] for row, b in zip(matrix, rhs, strict=True)]
    for j in range(n):
        pivot = next(i for i in range(j, n) if rows[i][j])
        rows[pivot], rows[j] = rows[j], rows[pivot]
        rows[j] = [x / rows[j][j] for x in rows[j]]
        for i in range(n):
            if i != j:
                rows[i] = [
                    a - rows[i][j] * b for a, b in zip(rows[i], rows[j], strict=True)
                ]
    return tuple(row[-1] for row in rows)


def weighted_solution(matrix, prior, target):
    """Minimize E[f^2] subject to A f = target via the dual normal equations."""
    cols = tuple(zip(*matrix, strict=True))
    masses = tuple(dot(prior, col) for col in cols)
    assert all(p > 0 for p in masses)
    scaled = tuple(
        tuple(x / p for x, p in zip(row, masses, strict=True)) for row in matrix
    )
    gram = tuple(tuple(dot(a, b) for b in matrix) for a in scaled)
    dual = solve(gram, target)
    weights = tuple(dot(col, dual) / p for col, p in zip(cols, masses, strict=True))
    assert tuple(dot(row, weights) for row in matrix) == target
    # For any other feasible f+z, Az=0, so the excess second moment is
    # exactly sum_i masses[i]*z[i]^2. All masses are strictly positive.
    assert all(
        p * w == dot(col, dual) for p, w, col in zip(masses, weights, cols, strict=True)
    )
    return weights, dual


def evaluate(rate):
    matrix = tuple(law(c, rate) for c in STATES)
    for c, row in zip(STATES, matrix, strict=True):
        assert sum(row) == 1 and min(row) >= 0
        for j in (0, 1):
            assert dot(row, (pair[j] for pair in OUTCOMES)) == Q(c, 2)
    if rate == 1:
        # Row for C=0 is the average of the other two, unlike its target.
        left = (Q(-1, 2), Q(-1, 2), Q(1))
        assert all(dot(left, col) == 0 for col in zip(*matrix, strict=True))
        assert dot(left, TARGET) == 1
        return {
            "feasible": False,
            "law": matrix,
            "left_null": left,
            "target_contrast": dot(left, TARGET),
        }
    weights, dual = weighted_solution(matrix, PRIOR, TARGET)
    # An independent check: P(disagreement|c)=(1-rate)*(4-c^2)/8.
    assert weights == tuple(-3 + 8 * Q(x != y) / (1 - rate) for x, y in OUTCOMES)
    variance = tuple(
        dot(row, ((w - mu) ** 2 for w in weights))
        for row, mu in zip(matrix, TARGET, strict=True)
    )
    avg = dot(PRIOR, variance)
    assert avg == 26 / (1 - rate) - Q(43, 4)
    return {
        "feasible": True,
        "law": matrix,
        "weights": weights,
        "dual": dual,
        "conditional_means": tuple(dot(row, weights) for row in matrix),
        "conditional_variance": variance,
        "mean_variance": avg,
        "marginal_variance": avg + Q(3, 16),
    }


def study():
    independent = evaluate(Q(0))
    rows = {}
    for rate in RATES:
        row = evaluate(rate)
        if row["feasible"]:
            row["excess"] = row["mean_variance"] - independent["mean_variance"]
            assert row["excess"] >= 0
        rows[str(rate)] = row
    return {
        "states": STATES,
        "outcomes": OUTCOMES,
        "prior": PRIOR,
        "target": TARGET,
        "rows": rows,
        "independent": independent,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
