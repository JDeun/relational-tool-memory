"""Exact replay of six choices between keeping, following and inverting."""

from itertools import product

import numpy as np

_TOL = 1e-12


def _counts(audit, switch):
    # Priors use halves, transitions use fiftieths, and observations use
    # tenths. The common denominator is 2 * 50 * 10**5 for all paths.
    correct = wrong = 0
    for past, current in product((9, 1), repeat=2):
        mass = switch if past != current else 50 - switch
        for rate, observed in zip((past, past, past, current), audit, strict=True):
            mass *= rate if observed else 10 - rate
        correct += mass * current
        wrong += mass * (10 - current)
    return correct, wrong


def replay(gap):
    """Integrate over four independent audits conditional on source history."""
    gap = np.asarray(gap)
    if (
        gap.shape != (2, 128)
        or gap.dtype != np.float64
        or not np.isfinite(gap).all()
        or (gap < 0).any()
    ):
        raise ValueError("Expected a nonnegative float64 gap per model and sentence")
    counts = np.zeros((2, 2, 128, 6, 3), dtype=np.int64)
    for env, switch in enumerate((1, 25)):
        for audit in product((False, True), repeat=4):
            right, wrong = _counts(audit, switch)
            probability = right / (right + wrong)
            evidence = np.log(right / wrong)
            skip = (right + wrong, 0, 0)
            follow = (0, right, wrong)
            invert = (0, wrong, right)
            for policy, threshold in ((0, gap), (1, gap / 4), (5, np.zeros_like(gap))):
                take = evidence > threshold + _TOL
                flip = evidence < -threshold - _TOL
                counts[env, :, :, policy] += np.where(
                    take[..., None], follow, np.where(flip[..., None], invert, skip)
                )
            if probability >= 0.7 - _TOL:
                fixed = follow
            elif probability <= 0.3 + _TOL:
                fixed = invert
            else:
                fixed = skip
            counts[env, :, :, 2] += fixed
            counts[env, :, :, 3] += follow
            counts[env, :, :, 4] += skip
    return counts / (2 * 50 * 10**5)
