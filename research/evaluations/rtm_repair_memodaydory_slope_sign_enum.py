"""Scalar enumeration of one-source label corrections with one situation held out."""

import math
from fractions import Fraction

import numpy as np


def _sum(terms):
    try:
        return math.fsum(terms)
    except OverflowError:
        # Intermediate overflow can occur before equally large terms cancel.
        # Keep rare out-of-range candidates exact until the minimum is known.
        return sum(map(Fraction.from_float, terms))


def exhaustive(gains, codes, held):
    """Return the worst total for each editable situation and each method.

    Bit k of a code selects label (code >> k) & 1. The additional deletion
    action contributes no terms, and the held-out source is never accumulated.
    """
    if (
        type(gains) is not np.ndarray
        or gains.shape != (8, 4, 2, 3)
        or gains.dtype != np.float64
        or not np.isfinite(gains).all()
        or type(codes) is not np.ndarray
        or codes.shape != (8,)
        or codes.dtype != np.uint8
        or not isinstance(held, (int, np.integer))
        or isinstance(held, bool)
        or not 0 <= held < 8
    ):
        raise ValueError(
            "Expected finite FP64 gains, eight uint8 codes and a held-out index"
        )
    held = int(held)
    sources = [i for i in range(8) if i != held]
    if codes[held] != 16 or (codes[sources] > 15).any():
        raise ValueError("Only the held-out source must have sentinel code 16")
    rows = {i: gains[i].tolist() for i in sources}

    def selected(i, code, method):
        return [row[(code >> bit) & 1][method] for bit, row in enumerate(rows[i])]

    lower = np.zeros((8, 3), np.float64)
    for method in range(3):
        original = {i: selected(i, int(codes[i]), method) for i in sources}
        for edited in sources:
            # Keep the individual terms so a large local cancellation cannot
            # discard the small contributions of a different source.
            fixed = [v for i in sources if i != edited for v in original[i]]
            worst = _sum(fixed)  # Whole-source deletion
            for code in range(16):
                worst = min(worst, _sum(fixed + selected(edited, code, method)))
            try:
                lower[edited, method] = float(worst)
            except OverflowError as exc:
                raise ValueError("Worst gain outside FP64 range") from exc
    return lower
