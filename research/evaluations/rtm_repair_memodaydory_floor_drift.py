"""Pairwise sensitivity of total runtime differences to within-batch drift."""

from fractions import Fraction

import numpy as np

_CANDIDATE = 2
_CONTROLS = (0, 3, 4, 7, 8)
_DENOMINATOR = 10 * 9


def _sign(value):
    return (value > 0) - (value < 0)


def _bounds(difference, numerator, percent):
    # Multiply both interval endpoints by the same positive denominator.
    center = difference * _DENOMINATOR * 100
    radius = percent * numerator
    return [_sign(center - radius), _sign(center + radius)]


def drift(ns, order):
    """Report worst-case timing signs per repeat and control.

    Each batch can have its own slope, common to all ten paths. A full
    first-to-last swing of delta times that batch's mean spans nine gaps.
    The interval is differenceNs +/- delta * slopeNumerator / 90.
    Negative means path 2 is faster. tieFraction is [numerator, denominator]
    for the smallest nonnegative delta allowing equality. Each comparison
    takes its own worst case, which need not be simultaneous across controls.
    """
    if (
        type(ns) is not np.ndarray
        or ns.shape != (3, 10, 8)
        or ns.dtype != np.int64
        or (ns <= 0).any()
    ):
        raise ValueError(
            "Expected positive int64 nanoseconds for three ten-path repeats"
        )
    if (
        type(order) is not np.ndarray
        or order.shape != (3, 8, 10)
        or order.dtype != np.int64
        or (np.sort(order, axis=-1) != np.arange(10)).any()
    ):
        raise ValueError("Expected one int64 ten-path permutation per batch")

    repeats = []
    # Convert before doing any sums, products or differences to avoid int64
    # overflow even for valid individual measurements near the type limit.
    for times, schedule in zip(ns.tolist(), order.tolist(), strict=True):
        totals = list(map(sum, times))
        batch_totals = list(map(sum, zip(*times, strict=True)))
        record = {}
        for control in _CONTROLS:
            difference = totals[_CANDIDATE] - totals[control]
            numerator = sum(
                abs(row.index(_CANDIDATE) - row.index(control)) * elapsed
                for row, elapsed in zip(schedule, batch_totals, strict=True)
            )
            tie = Fraction(abs(difference) * _DENOMINATOR, numerator)
            record[str(control)] = {
                "differenceNs": difference,
                "slopeNumerator": numerator,
                "tieFraction": [tie.numerator, tie.denominator],
                "signs1pct": _bounds(difference, numerator, 1),
                "signs5pct": _bounds(difference, numerator, 5),
            }
        repeats.append(record)
    return {
        "candidate": _CANDIDATE,
        "controls": list(_CONTROLS),
        "slopeDenominator": _DENOMINATOR,
        "repeats": repeats,
    }
