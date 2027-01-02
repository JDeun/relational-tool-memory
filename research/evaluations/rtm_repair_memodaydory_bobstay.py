"""BOBSTAY. Calibration with exact duplicates versus independent new events.

Only calibration counts repeat. Utilities include SHROUD's per-observation
deployment cost, with no invented acquisition cost for calibration cases.
All test decisions and expectations use integers or rational arithmetic.
"""

import json
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import cache

import rtm_repair_memodaydory_shroud as shroud

LOWER = F(7, 1888)
UPPER = F(9, 160)
INTERSECTIONS = (LOWER, F(1, 32), UPPER, F(3, 32))
SIZES = (16, 64, 256, 1024)
REPEATS = (1, 2, 4, 8)
TINY = F(1, 10**12)


def masses(n, p):
    """Yield binomial numerators over p.denominator**n from k=0 upward."""
    if n < 0 or not 0 <= p <= 1:
        raise ValueError("Invalid binomial parameters")
    a = p.numerator
    b = p.denominator - a
    if not b:
        for k in range(n + 1):
            yield int(k == n)
        return
    term = b**n
    for k in range(n + 1):
        yield term
        if k < n:
            term, rem = divmod(term * (n - k) * a, (k + 1) * b)
            if rem:
                raise ArithmeticError("Inexact probability recurrence")


def _crossing(n, p, level, strict):
    """First k where CDF(k) exceeds (or reaches) the requested level."""
    target = p.denominator**n * level.numerator
    cumulative = 0
    for k, mass in enumerate(masses(n, p)):
        cumulative += mass
        scaled = cumulative * level.denominator
        if scaled > target or (not strict and scaled == target):
            return k
    raise ArithmeticError("Missing CDF crossing")


@cache
def cutoffs(n, lower=LOWER, upper=UPPER):
    """Both inclusive one-sided p-values must be strictly below alpha."""
    if n < 1 or not 0 <= lower < upper <= 1:
        raise ValueError("Invalid calibration test")
    alpha = shroud.ALPHA
    # Right-tail test uses 1-CDF(k-1), left-tail test uses CDF(k).
    lo = _crossing(n, lower, 1 - alpha, True) + 1
    hi = _crossing(n, upper, alpha, False) - 1
    return lo, hi


def matched_window(bounds, repeats):
    """Map counts in a duplicated sample back to attainable event counts."""
    if repeats < 1:
        raise ValueError("Positive repeat count required")
    lo, hi = bounds
    return (lo + repeats - 1) // repeats, hi // repeats


@cache
def selection(n, p, bounds):
    """Exact switch probability. Stop after the last accepted count."""
    lo, hi = bounds
    if lo > hi:
        return F(0)
    if not 0 <= lo <= hi <= n:
        raise ValueError("Out-of-range count window")
    numerator = 0
    for k, mass in enumerate(masses(n, p)):
        if k >= lo:
            numerator += mass
        if k == hi:
            break
    return F(numerator, p.denominator**n)


def _tiny_tail(prob):
    # A displayed float of 1 need not mean the complementary tail is zero.
    for name, value in (("switch", prob), ("noSwitch", 1 - prob)):
        if 0 < value < TINY:
            with localcontext() as ctx:
                ctx.prec = 12
                number = Decimal(value.numerator) / Decimal(value.denominator)
                return {name: format(number, ".10E")}
    return None


def outcome(prob, baseline, alternative, best_control):
    expected = baseline + prob * (alternative - baseline)
    return {
        "switch": float(prob),
        "noSwitch": float(1 - prob),
        "tinyTail": _tiny_tail(prob),
        "exceedsAlpha": prob > shroud.ALPHA,
        "expectedNet": float(expected),
        "gainVsFirst": float(prob * (alternative - baseline)),
        "lossVsBestOfTwo": float(max(baseline, alternative) - expected),
        "lossVsBestFixed": float(max(best_control, alternative) - expected),
        "harmfulSwitch": float(prob if alternative < baseline else 0),
        "failsStrictSuperiority": float(prob if alternative <= best_control else 0),
    }


def compare(n, repeats, p, baseline, alternative, best_control):
    """Three designs with identical decision rules but different evidence."""
    total = n * repeats
    original = cutoffs(n)
    expanded = cutoffs(total)
    naive = matched_window(expanded, repeats)
    result = {}
    for name, events, counts in (
        ("eventOnce", n, original),
        ("naive", n, naive),
        ("newEvents", total, expanded),
    ):
        prob = selection(events, p, counts)
        row = outcome(prob, baseline, alternative, best_control)
        row["eventCounts"] = list(counts) if counts[0] <= counts[1] else None
        result[name] = row
        if name != "naive" and p in (LOWER, UPPER) and prob >= shroud.ALPHA:
            raise ArithmeticError("Boundary error is not strictly controlled")
    if (
        repeats == 1
        and not result["eventOnce"] == result["naive"] == result["newEvents"]
    ):
        raise ArithmeticError("A single copy changed the test")
    return result


def report():
    lines = {tree: shroud.line(tree) for tree in shroud.trees()}
    independent = shroud.choose(lines, shroud.SEMANTIC * shroud.DRIFT)
    controls = (shroud.FIRST, independent, "0", "1")
    if shroud.superiority(lines, controls) != (LOWER, UPPER):
        raise ArithmeticError("Mismatched SHROUD interval")
    cases = {}
    for x in INTERSECTIONS:
        values = {tree: lines[tree].value(x) for tree in (*controls, shroud.CANDIDATE)}
        baseline = values[shroud.FIRST]
        alternative = values[shroud.CANDIDATE]
        best_control = max(values[tree] for tree in controls)
        if (alternative > best_control) != (LOWER < x < UPPER):
            raise ArithmeticError("Unexpected decision region")
        grid = {
            str(n): {
                str(r): compare(n, r, x, baseline, alternative, best_control)
                for r in REPEATS
            }
            for n in SIZES
        }
        cases[str(x)] = {
            "firstNet": str(baseline),
            "candidateNet": str(alternative),
            "independentNet": str(values[independent]),
            "noProbeNet": [str(values[t]) for t in ("0", "1")],
            "bestControlNet": str(best_control),
            "strictlyBetter": alternative > best_control,
            "naiveBoundaryExcess": [
                [n, r]
                for n in SIZES
                for r in REPEATS
                if grid[str(n)][str(r)]["naive"]["exceedsAlpha"]
            ]
            if x in (LOWER, UPPER)
            else None,
            "grid": grid,
        }
    return {
        "first": shroud.FIRST,
        "candidate": shroud.CANDIDATE,
        "independent": independent,
        "alphaPerTail": str(shroud.ALPHA),
        "strictInterval": [str(LOWER), str(UPPER)],
        "tinyTailThreshold": str(TINY),
        "byIntersection": cases,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
