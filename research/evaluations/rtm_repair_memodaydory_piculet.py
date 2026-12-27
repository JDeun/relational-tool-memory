"""PICULET. Exact contraction of the negative fourth cumulant.

For one command let x = y + g, T = E[yyᵀ] and G = E[ggᵀ]. Independent
centered Gaussian noise adds six T-G products and three Wick G-G products
to each fourth moment. They cancel entrywise against the same terms from
the three pairings of S = T + G. Setting indices to (i,j,k,k) and summing
k contracts those pairings to tr(S) S + 2 S². No isotropy is required.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from math import prod

A, D = Q(6, 5), Q(9, 5)
LEVELS = (Q(1, 4), Q(4, 9), Q(3, 4), Q(1))
U = (Q(3, 5), Q(4, 5), Q(0))
V = (-Q(4, 5), Q(3, 5), Q(0))
PAIRS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
SLOTS = tuple(
    (pair, tuple(i for i in range(4) if i not in pair))
    for pair in combinations(range(4), 2)
)


def cancellation():
    """Compare formal monomials before any indices coincide, in any dimension."""
    expansion = Counter()
    noise = Counter()
    for left, right in PAIRS:
        for x, y in product("TG", repeat=2):
            if (x, y) != ("T", "T"):
                expansion[tuple(sorted(((x, left), (y, right))))] += 1
        noise[(("G", left), ("G", right))] += 1
    for pair, rest in SLOTS:
        noise[(("G", pair), ("T", rest))] += 1
    assert expansion == noise
    return {
        "mixed": len(SLOTS),
        "gaussian": len(PAIRS),
        "all_cancel": expansion == noise,
    }


def fourth(signal, cov, indices):
    """Raw fourth moment conditional on one deterministic signal."""
    y = [signal[i] for i in indices]

    def entry(pair):
        a, b = pair
        return cov[indices[a]][indices[b]]

    mixed = sum(entry(pair) * y[j] * y[k] for pair, (j, k) in SLOTS)
    wick = sum(entry(left) * entry(right) for left, right in PAIRS)
    return prod(y) + mixed + wick


def moments(p, cov):
    # For coincident auxiliary axes, only the total active mass matters.
    signals = Counter()
    for c, pc in ((1, p / 2), (-1, p / 2), (0, 1 - p)):
        for b0, b1, o in product((-1, 1), repeat=3):
            y = tuple(
                A * b0 * u + D * o * c * b1 * v for u, v in zip(U, V, strict=True)
            )
            signals[y] += pc / 8
    assert sum(signals.values()) == 1
    indices = range(len(cov))

    def matrix(fn):
        return tuple(tuple(fn(i, j) for j in indices) for i in indices)

    s = matrix(
        lambda i, j: cov[i][j] + sum(m * y[i] * y[j] for y, m in signals.items())
    )
    trace = sum(s[k][k] for k in indices)

    def contracted(i, j):
        fourth_sum = sum(
            m * fourth(y, cov, (i, j, k, k))
            for y, m in signals.items()
            for k in indices
        )
        return (
            trace * s[i][j] + 2 * sum(s[i][k] * s[k][j] for k in indices) - fourth_sum
        )

    return s, matrix(contracted)


def covariance(diagonal, vector):
    # A nonnegative diagonal plus an outer product is positive semidefinite.
    return tuple(
        tuple((diagonal[i] if i == j else Q(0)) + x * y for j, y in enumerate(vector))
        for i, x in enumerate(vector)
    )


def compare(p, examples):
    u_value = 2 * A**4
    v_value = (3 * p**2 - p) * D**4
    target = tuple(
        tuple(u_value * x * y + v_value * z * w for y, w in zip(U, V, strict=True))
        for x, z in zip(U, V, strict=True)
    )
    checks = {}
    for name, cov in examples.items():
        s, q = moments(p, cov)
        assert q == target
        checks[name] = {"S": s, "matches": q == target}
    return {
        "signal_variances": [A**2, p * D**2],
        "variance_tie": A**2 == p * D**2,
        "u": u_value,
        "v": v_value,
        "top": "tie" if u_value == v_value else ("u" if u_value > v_value else "v"),
        "Q": target,
        "checks": checks,
    }


def study():
    zero = (Q(0),) * 3
    examples = {
        "none": covariance(zero, zero),
        "isotropic": covariance((Q(16, 25),) * 3, zero),
        "correlated": covariance((Q(1, 2), Q(1), Q(3, 2)), (Q(1), -Q(2, 3), Q(1, 4))),
    }
    return {
        "cancellation": cancellation(),
        "axes": {"u": U, "v": V},
        "covariances": examples,
        "rows": {str(p): compare(p, examples) for p in LEVELS},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
