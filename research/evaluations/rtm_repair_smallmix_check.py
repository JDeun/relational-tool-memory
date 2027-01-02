"""Exact pooled-policy bounds obtained by integrating each inspection history."""

from fractions import Fraction
from math import comb

import numpy as np


def _probabilities(state):
    # The calibration count and the target errors share the same repeat rate.
    # Integrate over rates after multiplying their conditional probabilities.
    outcomes = {}
    for k, b, t in np.ndindex(17, 2, 2):
        joint = Fraction(0)
        for z in (16, 12, 8, 4, 0):
            mismatch = Fraction(z, 50)
            calibration = comb(16, k) * mismatch**k * (1 - mismatch) ** (16 - k)
            joint += calibration * Fraction(((80 - z, z), (z, 20 - z))[b][t], 100)
        outcomes[k, b, t] = joint / 5

    by_slot = [[Fraction(0) for _ in range(4)] for _ in range(16)]
    for k, w, v, b, t in np.ndindex(17, 4, 2, 2, 2):
        path = outcomes[k, b, t] * Fraction((7, 1, 1, 1)[w], 20)
        for slot, final in enumerate(state[k, w, v, b, t]):
            by_slot[slot][final] += path
    if any(sum(row) != 1 for row in by_slot):
        raise ValueError("Incomplete path distribution")
    return by_slot


def exact(index, state, raw, counts, mix):
    """Return the fixed-policy lower bound and the given mixture's upper bound."""
    index, state, raw, counts, mix = map(np.asarray, (index, state, raw, counts, mix))
    if (
        any(a.dtype.kind not in "iu" for a in (index, state, raw, counts, mix))
        or index.shape != (128, 3)
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or state.shape != (17, 4, 2, 2, 2, 16)
        or not np.isin(state, range(4)).all()
        or raw.shape != (13, 128, 83)
        or not np.isin(raw, (-1, 0, 1)).all()
        or counts.shape != (4, 16, 5)
        or (counts < 0).any()
        or (counts > 4096).any()
        or (counts.sum(-1, dtype=np.int64) != 4096).any()
        or mix.shape != (82,)
        or (mix < 0).any()
        or (mix > 16).any()
        or not 1 <= mix.sum(dtype=np.int64) <= 16
    ):
        raise ValueError("Invalid integer panel, policy counts or mixture")
    group, language, side = index.astype(np.int64).T
    slots = 2 * group + language
    if (np.bincount(slots, minlength=16) != 8).any():
        raise ValueError("Every decision must cover eight tickets")

    chances = _probabilities(state)
    actions = ((0, 1, 5, 9, 11), (0, 2, 6, 10, 12), (0, 3, 7, 10, 11), (0, 4, 8, 9, 12))
    mix = mix.astype(np.int64)
    counts = counts.astype(np.int64)
    # The integer dot products below cannot exceed 16 * 4096 in magnitude.
    # The unbounded numerator and denominator of each path stay in Fraction.
    signed = raw.astype(np.int64) * (1 - 2 * side)[None, :, None]
    fixed = [Fraction(0) for _ in range(82)]
    response = Fraction(0)
    for slot, weights in enumerate(chances):
        totals = signed[:, slots == slot].sum(1)
        for w, prob in enumerate(weights):
            selected = totals[list(actions[w])]
            margins = selected[:, :1] - selected[:, 1:]
            # One policy must act on the entire slot before any maximization.
            for j, gap in enumerate(counts[w, slot] @ margins):
                fixed[j] += prob * int(gap)
            response += prob * int(max(margins @ mix))
    # Margins sum half points over 128 tickets.
    lower = min(fixed) / (256 * 4096)
    upper = response / (256 * int(mix.sum()))
    return max(Fraction(0), lower), upper
