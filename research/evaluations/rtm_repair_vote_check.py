"""R6147 independent rational audit of noisy, possibly copied inspections."""

from fractions import Fraction
from itertools import product

import numpy as np

_PRICE = Fraction(1, 25)
_RATES = (Fraction(0), Fraction(1, 10), Fraction(1, 4), Fraction(1, 2))


def _trees(depth, prefix=()):
    """Enumerate complete sets of stopping prefixes, including immediate stop."""
    yield (prefix,)
    if depth:
        for left in _trees(depth - 1, prefix + (0,)):
            for right in _trees(depth - 1, prefix + (1,)):
                yield left + right


def _table(sources, rate):
    # After aligning the two hypotheses each fresh source is exchangeable.
    # A terminal prefix contributes its unconditional mass times the fee,
    # plus the smaller joint mass of the two complementary causes.
    terminal = {}
    fixed = []
    for depth in range(sources + 1):
        fixed.append(Fraction(0))
        for vote in product((0, 1), repeat=depth):
            ones = sum(vote)
            zeros = depth - ones
            a = rate**ones * (1 - rate) ** zeros / 2
            b = rate**zeros * (1 - rate) ** ones / 2
            terminal[vote] = min(a, b) + depth * _PRICE * (a + b)
            fixed[-1] += terminal[vote]

    # Enumerate the actual calls separately. A copy costs a call and shares
    # the error bit of the original source, including after alignment.
    calls = (0, 1, 2) if sources == 3 else (0, 0, 1)
    majority = 3 * _PRICE
    for errors in product((0, 1), repeat=sources):
        if sum(errors[j] for j in calls) >= 2:
            count = sum(errors)
            majority += rate**count * (1 - rate) ** (sources - count)
    minimum = min(sum(terminal[path] for path in tree) for tree in _trees(sources))
    return fixed[0], fixed[1], majority, fixed[-1], minimum


def verify(cost):
    """Check the five calibrated costs and apply the exact cross-rate gate."""
    cost = np.asarray(cost)
    if cost.shape != (2, 4, 5) or cost.dtype.kind != "f" or not np.isfinite(cost).all():
        raise ValueError("invalid calibrated cost table")
    rows = [[_table(n, q) for q in _RATES] for n in (3, 2)]
    expected = np.asarray(rows, dtype=np.float64)
    if np.max(np.abs(cost - expected)) > 1e-12:
        raise ValueError("cost differs from exhaustive stopping-policy audit")
    passed = []
    for conditions in rows:
        # Compare with one fixed policy across all four rates. The two-source
        # advantage is exactly the required 1/100, so retain rational arithmetic.
        fixed = min(sum(row[j] for row in conditions) for j in range(4))
        optimal = sum(row[4] for row in conditions)
        passed.append(
            fixed - optimal >= len(conditions) * Fraction(1, 100)
            and all(row[4] <= min(row[:4]) for row in conditions)
        )
    return {"passed": np.asarray(passed, dtype=bool), "minimum": expected[..., 4]}
