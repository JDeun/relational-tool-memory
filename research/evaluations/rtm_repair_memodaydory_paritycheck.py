"""Exact paired-score attribution by replaying all component orders."""

from fractions import Fraction
from itertools import permutations
from math import isfinite


def _pair(values):
    if not isinstance(values, tuple) or len(values) != 2:
        raise ValueError("Expected a pair of scores")
    if any(
        type(v) is not int and (type(v) is not float or not isfinite(v)) for v in values
    ):
        raise ValueError("Expected finite Python integer or float scores")
    return tuple(map(Fraction, values))


def _split(a, b):
    mean = (a + b) / 2
    half_gap = (a - b) / 2
    return (mean, mean), (half_gap, -half_gap)


def audit(x, p, n, d, y):
    """Return 24-order repair and damage counts and decisions for all 16 subsets."""
    if not isinstance(y, tuple) or len(y) != 2 or not all(type(v) is bool for v in y):
        raise ValueError("Expected a pair of Boolean answers")
    x, p, n, d = map(_pair, (x, p, n, d))
    odd = [(p[i] - n[i]) / 2 - d[i] + x[i] for i in (0, 1)]
    even = [(p[i] + n[i]) / 2 - x[i] for i in (0, 1)]
    components = (*_split(*odd), *_split(*even))
    for j, (a, b) in enumerate(components):
        if b != (-a if j % 2 else a):
            raise ArithmeticError("Inconsistent source-exchange symmetry")

    # Remove the lowest selected bit to find an already computed subset.
    states = [d]
    for mask in range(1, 16):
        bit = mask & -mask
        prev = states[mask ^ bit]
        step = components[bit.bit_length() - 1]
        states.append((prev[0] + step[0], prev[1] + step[1]))
    if states[-1] != p:
        raise ArithmeticError("The four contributions do not reconstruct the scores")
    masks = [[a > 0, b > 0] for a, b in states]
    fixed = [[0, 0] for _ in components]
    lost = [[0, 0] for _ in components]
    for order in permutations(range(4)):
        before = 0
        for j in order:
            after = before | (1 << j)
            for i in (0, 1):
                if masks[before][i] != masks[after][i]:
                    counts = fixed if masks[after][i] == y[i] else lost
                    counts[j][i] += 1
            before = after
    for i in (0, 1):
        net = sum(fixed[j][i] - lost[j][i] for j in range(4))
        if net != 24 * ((masks[-1][i] == y[i]) - (masks[0][i] == y[i])):
            raise ArithmeticError("Attribution totals changed the net answer count")
    return {"fixed": fixed, "lost": lost, "masks": masks}
