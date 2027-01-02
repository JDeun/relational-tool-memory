"""Exact moments of the change in summed batch maxima under shared shuffling."""

from collections import defaultdict
from fractions import Fraction
from itertools import pairwise
from math import comb


def _steps(values, power):
    """Write max(S)^power as a sum of coefficients times 1{S subset of A}."""
    levels = sorted(set(values))
    # Start at the largest level and subtract every gap above the maximum.
    yield (1 << len(values)) - 1, levels[-1] ** power
    for low, high in pairwise(levels):
        mask = sum(1 << i for i, value in enumerate(values) if value <= low)
        if mask.bit_count() >= 4:
            yield mask, low**power - high**power


def _disjoint(a, b, shared):
    """Count ordered disjoint batches S in A and T in B, given set sizes."""
    # If S uses r elements of the intersection, T has b-r choices of rows.
    return sum(
        comb(shared, r) * comb(a - shared, 4 - r) * comb(b - r, 4) for r in range(5)
    )


def verify(before, after, power):
    """Return the exact mean and population variance for 8 or 32 paired rows.

    Each batch contributes max(after)^power - max(before)^power once.
    The permutation is common to both sets of lengths.
    """
    if (
        type(power) is not int
        or power not in (1, 2)
        or type(before) is not tuple
        or type(after) is not tuple
        or len(before) not in (8, 32)
        or len(after) != len(before)
        or any(type(x) is not int or x <= 0 for x in before + after)
    ):
        raise ValueError(
            "Expected 8 or 32 paired positive integer lengths and power 1 or 2"
        )

    weights = defaultdict(int)
    for values, sign in ((after, 1), (before, -1)):
        for mask, step in _steps(values, power):
            weights[mask] += sign * step
    terms = [(mask, mask.bit_count(), c) for mask, c in weights.items() if c]

    n = len(before)
    batches = n // 4
    ways = comb(n, 4)
    ordered_pairs = ways * comb(n - 4, 4)
    first = same = separate = 0
    for left, a, x in terms:
        first += x * comb(a, 4)
        for right, b, y in terms:
            shared = (left & right).bit_count()
            same += x * y * comb(shared, 4)
            separate += x * y * _disjoint(a, b, shared)

    mean = Fraction(batches * first, ways)
    second = Fraction(batches * same, ways) + Fraction(
        batches * (batches - 1) * separate, ordered_pairs
    )
    return mean, second - mean**2
