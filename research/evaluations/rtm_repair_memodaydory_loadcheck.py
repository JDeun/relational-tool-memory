"""Exact support and copositivity checks for uncertain batch frequencies."""

from itertools import combinations
from numbers import Integral


def _integer(x):
    if isinstance(x, bool) or not isinstance(x, Integral):
        raise TypeError("Expected an integer, excluding booleans")
    return int(x)


def _unit_time(points):
    """Check 21 T_B H_A - 20 T_A H_B on the simplex, given positive hits.

    Fix r = H_B / H_A at any potential violation. The constraint H_B = r H_A
    and sum(q) = 1 define a slice where 21 T_B - 20 r T_A is linear.
    Its minimum occurs at a vertex with at most two nonzero weights.
    Thus a violation must also occur on some one- or two-point support.
    """
    diagonal = [21 * tb * ha - 20 * ta * hb for ta, ha, tb, hb in points]
    if min(diagonal) < 0:
        return False
    for i, j in combinations(range(len(points)), 2):
        ta, ha, tb, hb = points[i]
        sa, ka, sb, kb = points[j]
        cross = 21 * (tb * ka + sb * ha) - 20 * (ta * kb + sa * hb)
        # a*x² + cross*x*y + b*y² >= 0 for all x,y >= 0 iff
        # cross >= -2*sqrt(a*b) when both diagonal terms are nonnegative.
        if cross < 0 and cross * cross > 4 * diagonal[i] * diagonal[j]:
            return False
    return True


def verify(rows, bp):
    """Check positivity, strict accuracy, per-hit time and peak RSS for all q."""
    bp = _integer(bp)
    data = [tuple(map(_integer, row)) for row in rows]
    n = len(data)
    if not 2 <= n <= 8 or not 0 <= bp <= 10000:
        raise ValueError("Invalid batch count or basis points")
    for ta, ha, ma, tb, hb, mb in data:
        if min(ta, ma, tb, mb) <= 0 or not (0 <= ha <= 8 and 0 <= hb <= 8):
            raise ValueError("Invalid time, number of hits or peak RSS")

    # At q=e_i, multiply each average by the common denominator 10000*n.
    columns = (0, 1, 3, 4)
    base = [(10000 - bp) * sum(row[c] for row in data) for c in columns]
    points = [
        tuple(b + bp * n * row[c] for b, c in zip(base, columns, strict=True))
        for row in data
    ]
    both = all(min(ha, hb) > 0 for _, ha, _, hb in points)
    strict = all(ha > hb for _, ha, _, hb in points)
    unit = both and _unit_time(points)

    # Below 100% contamination every batch remains in support. At 100%,
    # singleton checks are necessary and imply the bound on every subset.
    if bp < 10000:
        peak = 20 * max(row[2] for row in data) <= 21 * max(row[5] for row in data)
    else:
        peak = all(20 * row[2] <= 21 * row[5] for row in data)
    return both, strict, unit, peak
