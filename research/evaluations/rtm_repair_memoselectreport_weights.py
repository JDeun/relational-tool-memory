"""R8248. Integrate audit-based routing with a request-specific evidence gap."""

from fractions import Fraction
from math import lcm, log

import numpy as np
from rtm_repair_memofreshaudit_weights import _TOL, _joint


def _directions(gap, correct, wrong):
    # Conditioning on the four audits cancels the same factor in both odds.
    evidence = log(float(correct / wrong))
    accuracy = correct / (correct + wrong)
    source = int(accuracy >= Fraction(7, 10) - _TOL) - int(
        accuracy <= Fraction(3, 10) + _TOL
    )
    directions = np.empty((*gap.shape, 6), np.int8)
    for j, threshold in enumerate((gap, gap / 4)):
        directions[..., j] = np.where(
            evidence > threshold + 1e-12,
            1,
            np.where(evidence < -threshold - 1e-12, -1, 0),
        )
    directions[..., 2:] = (
        source,
        1,
        0,
        int(evidence > 1e-12) - int(evidence < -1e-12),
    )
    return directions


def weights(gap):
    """Return skip, correct and inverted masses per environment, model, word and policy."""
    gap = np.asarray(gap)
    if (
        gap.shape != (2, 128)
        or gap.dtype != np.float64
        or not np.isfinite(gap).all()
        or (gap < 0).any()
    ):
        raise ValueError(
            "Expected nonnegative finite float64 gaps for two models and 128 words"
        )
    result = np.empty((2, 2, 128, 6, 3), np.float64)
    for i, switch in enumerate((Fraction(1, 50), Fraction(1, 2))):
        events = [
            _joint(3, old, fresh, switch) for old in range(4) for fresh in range(2)
        ]
        # Every event is rational. Use exact integer weights through the sum,
        # then convert to float64 once for each effective response branch.
        unit = lcm(*(value.denominator for pair in events for value in pair))
        totals = np.zeros((2, 128, 6, 3), np.int64)
        for correct, wrong in events:
            direction = _directions(gap, correct, wrong)
            yes, no = int(unit * correct), int(unit * wrong)
            follow, invert = direction == 1, direction == -1
            totals[..., 0] += (direction == 0) * (yes + no)
            totals[..., 1] += follow * yes + invert * no
            totals[..., 2] += follow * no + invert * yes
        result[i] = totals / unit
    return result
