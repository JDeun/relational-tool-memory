"""Brute-force audit of common scalar offsets on two-source FP32 scores."""

from fractions import Fraction

import numpy as np


def verify(base, target, enable, result):
    """Check exact disagreement minima and control offsets without a sweep."""
    if (
        type(base) is not np.ndarray
        or base.ndim != 2
        or not len(base)
        or base.shape[1] != 2
        or base.dtype != np.float32
        or not np.isfinite(base).all()
        or type(target) is not np.ndarray
        or target.dtype != np.bool_
        or target.shape != base.shape
        or type(enable) is not np.ndarray
        or enable.dtype != np.bool_
        or enable.shape != (len(base),)
        or not isinstance(result, dict)
    ):
        raise ValueError(
            "Expected finite paired FP32 scores, boolean flags and a scorecard"
        )

    active = []
    off = order = 0
    for row, labels, enabled in zip(
        base.tolist(), target.tolist(), enable.tolist(), strict=True
    ):
        if not enabled:
            off += sum((x > 0) != y for x, y in zip(row, labels, strict=True))
            continue
        # A mixed pair can match both signs iff the requested positive has
        # the strictly larger score. Equal signs can always be matched.
        if labels[0] != labels[1]:
            positive = 0 if labels[0] else 1
            order += row[positive] <= row[1 - positive]
        active.extend((-Fraction(x), y) for x, y in zip(row, labels, strict=True))

    def mistakes(shift):
        return off + sum((shift > threshold) != label for threshold, label in active)

    # A tie is negative, so every interval ending at a threshold is
    # represented by the threshold itself. Include the all-positive tail.
    trials = {threshold for threshold, _ in active}
    trials.add(max(trials, default=0) + 1)
    # These are the exact FP32 constants. Any nonzero sum of two finite
    # FP32 values has magnitude at least 2**-149, so rounding cannot turn
    # a positive into zero or change its sign.
    expected = {
        "minimum": min(mistakes(shift) for shift in trials),
        "pairwise": off + order,
        "off": off,
        "order": order,
        "small": mistakes(Fraction(13421773, 2**25)),
        "large": mistakes(Fraction(13421773, 2**24)),
        "unchanged": mistakes(0),
    }
    for key, value in expected.items():
        if type(result.get(key)) is not int or result[key] != value:
            raise ValueError(f"Incorrect scalar-offset field {key}")
    return True
