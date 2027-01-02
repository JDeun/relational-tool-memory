"""Exact reachability by pruning partial sign assignments for paired scores."""

from fractions import Fraction
from itertools import combinations

import numpy as np


def _lines(scores):
    if (
        type(scores) is not np.ndarray
        or scores.ndim != 2
        or scores.shape[1] != 2
        or not 1 <= len(scores) <= 8
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected one to eight finite FP32 score pairs")

    # Every FP32 value is an integer multiple of 2**-149. Work in units
    # of 2**-150 so that neither the pair mean nor its contrast loses bits.
    def ticks(value):
        num, den = value.as_integer_ratio()
        return num * ((1 << 149) // den)

    lines = []
    for row in scores.tolist():
        x, y = map(ticks, row)
        lines.extend(((x + y, x - y), (x + y, y - x)))
    return lines


def _restrict(interval, a, k, strict):
    """Intersect with a + k*t > 0, or >= 0 if the boundary is allowed."""
    if not k:
        return interval if a > 0 or (not strict and a == 0) else None
    lo, hi, left_open, right_open = interval
    bound = Fraction(-a, k)
    if k > 0:
        if bound > lo:
            lo, left_open = bound, strict
        elif bound == lo:
            left_open |= strict
    elif bound < hi:
        hi, right_open = bound, strict
    elif bound == hi:
        right_open |= strict
    if lo > hi or (lo == hi and (left_open or right_open)):
        return None
    return lo, hi, left_open, right_open


def _extend(interval, lines, mask, index, earlier, free):
    a, k = lines[index]
    positive = bool(mask & (1 << index))
    sign = 1 if positive else -1
    if not free:
        return _restrict(interval, sign * a, sign * k, positive)
    # A shared b exists iff every positive line strictly exceeds every
    # negative line. Only comparisons involving the new bit remain to check.
    for j in earlier:
        if bool(mask & (1 << j)) != positive:
            c, m = lines[j]
            interval = _restrict(interval, sign * (a - c), sign * (k - m), True)
            if interval is None:
                break
    return interval


def _masks(lines, family):
    lo, hi = (1 if family == "plain" else 0), (0 if family == "mean" else 1)
    active = {0: (lo, hi, False, False)}
    for i in range(len(lines)):
        kept = {}
        for mask, interval in active.items():
            for candidate in (mask, mask | (1 << i)):
                allowed = _extend(
                    interval, lines, candidate, i, range(i), family != "shrink"
                )
                if allowed is not None:
                    kept[candidate] = allowed
        active = kept
    return tuple(sorted(active))


def verify(scores, families):
    """Compare all four sorted tuples of reachable positive-bit masks."""
    lines = _lines(scores)
    names = ("plain", "mean", "shrink", "joint")
    if type(families) is not dict or set(families) != set(names):
        raise ValueError("Expected exactly four mask families")
    for name in names:
        masks = families[name]
        if (
            type(masks) is not tuple
            or any(type(mask) is not int for mask in masks)
            or masks != _masks(lines, name)
        ):
            raise ValueError(f"Incorrect {name} masks")
    return True


def witness(scores, target_mask):
    """Return the first smallest jointly infeasible set of requested signs."""
    lines = _lines(scores)
    if type(target_mask) is not int or not 0 <= target_mask < (1 << len(lines)):
        raise ValueError("Invalid target mask")

    def possible(indices):
        interval = (0, 1, False, False)
        for pos, i in enumerate(indices):
            interval = _extend(interval, lines, target_mask, i, indices[:pos], True)
            if interval is None:
                return False
        return True

    all_indices = range(len(lines))
    if possible(all_indices):
        return ()
    # Each sign defines a convex subset of the (t,b) strip. Single signs
    # are feasible, and Helly's theorem bounds a certificate by three signs.
    for size in (2, 3):
        for indices in combinations(all_indices, size):
            if not possible(indices):
                return indices
    raise ValueError("Missing joint infeasibility certificate")
