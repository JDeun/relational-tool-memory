"""Execution-position sensitivity for measured paired costs. Exact integer comparisons."""

from fractions import Fraction
from numbers import Integral


def _ints(values):
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
        raise TypeError("Integer operands required")
    return tuple(int(v) for v in values)


def bounds(a, b, u, v, slots, left, right):
    """Extreme linear forms for a common or a separate slope per batch."""
    slots, left, right = _ints((slots, left, right))
    if (
        slots < 2
        or min(left, right) < 1
        or not all(isinstance(z, tuple) for z in (a, b, u, v))
        or not 1 <= len(a) <= 8
        or not len(a) == len(b) == len(u) == len(v)
    ):
        raise ValueError("Bad shape, slots or weights")
    a, b, u, v = map(_ints, (a, b, u, v))
    if (
        min(a + b) <= 0
        or min(u + v) < 0
        or max(u + v) >= slots
        or any(i == j for i, j in zip(u, v, strict=True))
    ):
        raise ValueError("Bad paired times or positions")
    m = slots - 1
    constant = m * (left * sum(a) - right * sum(b))
    slopes = [
        left * x * (2 * i - m) - right * y * (2 * j - m)
        for x, y, i, j in zip(a, b, u, v, strict=True)
    ]

    def interval(w):
        return [(constant, -w), (constant, w)]

    return {
        "shared": interval(abs(sum(slopes))),
        "separate": interval(sum(map(abs, slopes))),
    }


def signs(c, w, num, den):
    """Endpoint signs at the prescribed fractional amplitude."""
    if any(
        isinstance(x, bool) or not isinstance(x, Integral) for x in (c, w, num, den)
    ):
        raise ValueError("Use integer numerators and denominators")
    c, w, num, den = map(int, (c, w, num, den))
    if w < 0 or not 0 <= num < den:
        raise ValueError("Amplitude must lie in [0,1) and width be nonnegative")
    return [(x > 0) - (x < 0) for x in (c * den - w * num, c * den + w * num)]


def describe(a, b, u, v, slots, left, right):
    from rtm_repair_memodaydory_skewcheck import vertices

    args = a, b, u, v, slots, left, right
    exact = bounds(*args)
    if exact != vertices(*args):
        raise ArithmeticError("Slope enumeration mismatch")
    result = {}
    for mode, (_, (c, w)) in exact.items():
        boundary = Fraction(abs(c), w) if w else None
        result[mode] = {
            "intercept": c,
            "width": w,
            "touch": [boundary.numerator, boundary.denominator] if w else None,
            "canCross": abs(c) < w,
            "at1pct": signs(c, w, 1, 100),
            "at5pct": signs(c, w, 5, 100),
        }
    return result
