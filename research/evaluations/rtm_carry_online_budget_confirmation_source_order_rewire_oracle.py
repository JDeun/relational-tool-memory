"""R5714. Known-rate reference policy conditional on a changed anchor."""

from fractions import Fraction
from itertools import product
from numbers import Real

import numpy as np

_FEE = Fraction(3, 50)


def _worlds(rate, coupled):
    """Enumerate sentinel rewire, target rewire and scope, in that order."""
    prior = (1 - rate, rate)
    for sentinel, target, shared in product((0, 1), repeat=3):
        if coupled:
            weight = prior[sentinel] if sentinel == target else Fraction(0)
        else:
            weight = prior[sentinel] * prior[target]
        # With the anchor already changed, both scopes have prior 1/2.
        moved = (int(shared and target == 0), int(shared and target == 1))
        yield weight / 2, sentinel if shared else -1, moved


def _posterior(worlds, fallback):
    mass = sum(weight for weight, _, _ in worlds)
    if not mass:
        return fallback
    return tuple(
        sum(weight * moved[i] for weight, _, moved in worlds) / mass for i in range(2)
    )


def oracle(r, coupled):
    """Return action, prior, unchanged/changed reply posteriors and total risk.

    Action -1 skips, 0 checks the historically linked sentinel and 1 checks
    the other. Target probabilities use the same historical ordering. Risk
    includes one fee per check and is conditional on the anchor having changed.
    """
    if not isinstance(r, Real) or isinstance(r, bool) or not 0 <= r <= 1:
        raise ValueError("Expected a rewire probability in [0,1]")
    if not isinstance(coupled, (bool, np.bool_)):
        raise TypeError("Expected a boolean coupling flag")

    # Preserve exact comparisons of the supplied decimal rates and the fee.
    worlds = tuple(_worlds(Fraction(str(r)), coupled))
    before = _posterior(worlds, None)
    candidates = []
    for action in (-1, 0, 1):
        replies = [before, before]
        risk = Fraction(0)
        if action != -1:
            risk += _FEE
            for reply in (0, 1):
                branch = [w for w in worlds if (w[1] == action) == reply]
                replies[reply] = _posterior(branch, before)
        for weight, changed_sentinel, moved in worlds:
            pred = replies[int(action >= 0 and changed_sentinel == action)]
            # Each two-label categorical Brier is twice the squared error.
            # The mean across the two targets cancels that factor of two.
            risk += weight * sum((p - y) ** 2 for p, y in zip(pred, moved, strict=True))
        candidates.append((risk, action, *replies))

    # Cost ties select skip, then the historically linked sentinel.
    risk, action, unchanged, changed = min(candidates)
    return (
        action,
        np.array(before, dtype=float),
        np.array(unchanged, dtype=float),
        np.array(changed, dtype=float),
        float(risk),
    )
