"""Exact robustness of paired time per correct answer to batch reweighting."""

from fractions import Fraction
from itertools import combinations
from numbers import Integral

SCALE = 10000
FIELDS = ("positive", "accuracy", "cost", "peak")


def _num(x):
    if not isinstance(x, Integral) or isinstance(x, bool):
        raise TypeError("Expected integers")
    return int(x)


def _validated(rows):
    rows = tuple(tuple(map(_num, r)) for r in rows)
    if not 2 <= len(rows) <= 8 or any(len(r) != 6 for r in rows):
        raise ValueError("Expected two to eight paired batches")
    for t, h, m, u, k, p in rows:
        if min(t, m, u, p) <= 0 or min(h, k) < 0 or max(h, k) > 8:
            raise ValueError("Invalid time, hit count or peak")
    return rows


def _vertices(rows, bp):
    sums = tuple(map(sum, zip(*rows, strict=True)))
    return [
        tuple(
            (SCALE - bp) * s + len(rows) * bp * x for x, s in zip(r, sums, strict=True)
        )
        for r in rows
    ]


def _slack(row):
    t, h, _, u, k, _ = row
    return 21 * u * h - 20 * t * k


def _cost_failure(points):
    """Return a sparse witness in q, never a claimed global maximizer."""
    for i, r in enumerate(points):
        if min(r[1], r[4]) == 0 or _slack(r) < 0:
            return [i, i, 0, 1]
    for (i, left), (j, right) in combinations(enumerate(points), 2):
        c = _slack(left)
        a = _slack(tuple(r - l for r, l in zip(right, left, strict=True)))
        b = _slack(right) - a - c
        if a > 0 and 0 < -b < 2 * a and 4 * a * c < b * b:
            weight = Fraction(-b, 2 * a)
            return [i, j, weight.numerator, weight.denominator]
    return None


def evaluate(rows, bp):
    rows = _validated(rows)
    bp = _num(bp)
    if not 0 <= bp <= SCALE:
        raise ValueError("Replacement weight outside [0,10000]")
    points = _vertices(rows, bp)
    positive = all(min(r[1], r[4]) > 0 for r in points)
    accuracy = all(r[1] > r[4] for r in points)
    failure = _cost_failure(points)
    peak = (
        all(20 * r[2] <= 21 * r[5] for r in rows)
        if bp == SCALE
        else 20 * max(r[2] for r in rows) <= 21 * max(r[5] for r in rows)
    )
    return (positive, accuracy, failure is None, peak), failure


def limits(rows):
    """Last passing basis point. The uncertainty sets are nested."""
    from rtm_repair_memodaydory_loadcheck import verify

    rows = _validated(rows)
    tested = {}

    def test(bp):
        if bp not in tested:
            status, witness = evaluate(rows, bp)
            if status != verify(rows, bp):
                raise ArithmeticError("Independent weight check disagrees")
            if witness is not None:
                i, j, n, d = witness
                left, right = _vertices(rows, bp)[i], _vertices(rows, bp)[j]
                pair = [(d - n) * a + n * b for a, b in zip(left, right, strict=True)]
                if (
                    not 0 <= n <= d
                    or d <= 0
                    or (min(pair[1], pair[4]) > 0 and _slack(pair) >= 0)
                ):
                    raise ArithmeticError("Invalid failure witness")
            tested[bp] = status, witness
        return tested[bp][0]

    boundaries = {}
    for i, name in enumerate(FIELDS):
        lo, hi = -1, SCALE + 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if test(mid)[i]:
                lo = mid
            else:
                hi = mid
        boundaries[name] = lo if lo >= 0 else None
    bad = boundaries["cost"]
    bad = 0 if bad is None else bad + 1
    uniform = test(0)
    test(SCALE)
    return {
        "uniform": list(uniform),
        "maxBasisPoints": boundaries,
        "firstCostFailure": None if bad > SCALE else {"bp": bad, "q": tested[bad][1]},
    }
