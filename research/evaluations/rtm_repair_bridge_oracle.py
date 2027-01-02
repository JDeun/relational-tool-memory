"""Exact reference for a missing source/context link and a paid second report."""

from fractions import Fraction
from itertools import product
from math import prod
from numbers import Integral

_EDGES = ((0, 1), (1, 1), (1, 0), (0, 2), (2, 2), (2, 0))
_FEE = Fraction(1, 25)


def distribution(percent=5):
    """Map six correctness signs to (history mass, next report reliability)."""
    if not isinstance(percent, Integral) or percent not in (5, 12):
        raise ValueError("Expected an integer error percentage of 5 or 12")
    flip = int(percent)
    keep = 100 - flip
    histories = tuple(product((-1, 1), repeat=6))
    mass = dict.fromkeys(histories, 0)
    good = dict.fromkeys(histories, 0)
    # A historical edge contributes keep or flip units of mass out of 100.
    # Every assignment of the six latent bits has equal prior mass.
    for latent in product((0, 1), repeat=6):
        source, context = latent[:3], latent[3:]
        expected = tuple(1 if source[s] == context[c] else -1 for s, c in _EDGES)
        correct = keep if source[0] == context[0] else flip
        for history in histories:
            weight = prod(
                keep if a == b else flip for a, b in zip(history, expected, strict=True)
            )
            mass[history] += weight
            good[history] += weight * correct
    return {
        h: (Fraction(mass[h], 64 * 100**6), Fraction(good[h], 100 * mass[h]))
        for h in histories
    }


def optimum(percent=5):
    """Minimize error plus inspection fees, reporting all three exact averages."""
    buy = error = Fraction(0)
    reliable = Fraction(9, 10)
    for mass, p in distribution(percent).values():
        # The balanced target leaves p unchanged after seeing the raw report.
        # In each branch the less probable target incurs the decision loss.
        stop = min(p, 1 - p)
        agree = min(p * reliable, (1 - p) * (1 - reliable))
        disagree = min(p * (1 - reliable), (1 - p) * reliable)
        inspect = agree + disagree
        if inspect + _FEE < stop:
            buy += mass
            error += mass * inspect
        else:
            error += mass * stop
    return {"buy": buy, "error": error, "cost": error + _FEE * buy}
