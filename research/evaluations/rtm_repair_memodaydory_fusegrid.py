"""Enumerate exact positive masks under a panel-wide shrink and offset."""

from fractions import Fraction
from itertools import combinations, pairwise

import numpy as np


def _units(word):
    """Decode a finite binary32 value in integer units of 2^-149."""
    sign, magnitude = divmod(int(word), 1 << 31)
    exponent, fraction = divmod(magnitude, 1 << 23)
    units = ((1 << 23) + fraction) << (exponent - 1) if exponent else fraction
    return -units if sign else units


def _samples(lines):
    # A score crossing zero can change the strict positive set at b=0.
    # Two scores exchanging order can change the sets available with free b.
    cuts = {Fraction(0), Fraction(1)}
    for (a, u), (b, v) in combinations([*lines, (0, 0)], 2):
        if u != v:
            t = Fraction(b - a, u - v)
            if 0 < t < 1:
                cuts.add(t)
    ordered = sorted(cuts)
    yield from ordered
    for left, right in pairwise(ordered):
        yield (left + right) / 2


def _offsets(values):
    """As b increases, all scores at one level turn positive together."""
    levels = {}
    for bit, value in enumerate(values):
        levels[value] = levels.get(value, 0) | (1 << bit)
    mask = 0
    yield mask
    for level in sorted(levels, reverse=True):
        mask |= levels[level]
        yield mask


def families(scores):
    """Return all jointly attainable strict-positive masks for one panel.

    Bit 2*i+side indexes the indicated entry of pair i. With a free shared
    offset, plain uses t=1 and mean uses t=0. Shrink fixes b=0 while joint
    allows both shared parameters to vary, with 0 <= t <= 1.
    """
    if (
        type(scores) is not np.ndarray
        or scores.dtype != np.float32
        or scores.ndim != 2
        or scores.shape[1] != 2
        or not 1 <= len(scores) <= 8
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected one to eight finite binary32 score pairs")

    # Twice the scaled midpoint and half-difference are both integers.
    lines = []
    for first, second in scores.view(np.uint32):
        x, y = _units(first), _units(second)
        lines.extend(((x + y, x - y), (x + y, y - x)))

    masks = {name: set() for name in ("plain", "mean", "shrink", "joint")}
    for t in _samples(lines):
        # The omitted denominator is positive and common to the whole panel.
        values = [a * t.denominator + u * t.numerator for a, u in lines]
        masks["shrink"].add(sum(1 << i for i, v in enumerate(values) if v > 0))
        free = tuple(_offsets(values))
        masks["joint"].update(free)
        if t == 0:
            masks["mean"].update(free)
        elif t == 1:
            masks["plain"].update(free)
    return {name: tuple(sorted(choices)) for name, choices in masks.items()}
