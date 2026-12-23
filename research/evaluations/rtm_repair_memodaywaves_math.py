"""Independent closed forms for the two-wave, eight-probe rule.

A change among the first k groups triggers one confirmation. This costs
coverage of the eighth group. In an independent world each unqueried site
has error probability p if left alone and 1-p if predicted to change. Thus
one only needs the expected number of positive predictions propagated to
unqueried sites, even when the confirmation contradicts the first response.
"""

from fractions import Fraction

import numpy as np


def risks():
    """Expected mistakes by change rate, common/independent regime and k=1..7."""
    out = np.empty((3, 2, 7), dtype=object)
    for i, p in enumerate((Fraction(1, 4), Fraction(1, 8), Fraction(3, 8))):
        for k in range(1, 8):
            quiet = (1 - p) ** k
            trigger = 1 - quiet
            # Common changes guarantee agreement. Only an entirely unvisited
            # group can be wrong, and its change is independent of the trigger.
            out[i, 0, k - 1] = trigger * 8 * p

            # With no trigger, any second-wave changes propagate to seven peers.
            late = quiet * (8 - k) * p * 7
            # Given a trigger, the expected number of changed first probes is
            # k*p/trigger. Another 7-k groups get their first probe. Seven
            # predictions per positive group overcounts one explicitly checked
            # site in the confirmed group. A contradiction stops all sharing.
            changed = k * p / trigger + (7 - k) * p
            confirmed = trigger * p * (7 * changed - 1)
            out[i, 1, k - 1] = 56 * p + (1 - 2 * p) * (late + confirmed)
    return out


def rounds():
    """Equal-duration waits for caps 1, 2, 4, 7, 8 by first-wave size k=1..7.

    The second wave waits for the entire first wave. Its size is always 8-k,
    regardless of whether it includes a confirmation.
    """
    cap = np.array([1, 2, 4, 7, 8])[:, None]
    first = np.arange(1, 8)
    return (first + cap - 1) // cap + (8 - first + cap - 1) // cap
