"""Exact reply-branch probabilities for four audits across a possible switch."""

from fractions import Fraction
from math import comb

import numpy as np

_GOOD = Fraction(9, 10)
_BAD = 1 - _GOOD
_TOL = Fraction(1, 10**12)


def _binomial(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def _joint(before, old_hits, fresh_hits, switch):
    """Joint masses of the audit counts and each outcome of a separate target."""
    correct = incorrect = Fraction(0)
    for old in (_GOOD, _BAD):
        initial = _binomial(before, old_hits, old) / 2
        for now in (_GOOD, _BAD):
            transition = 1 - switch if now == old else switch
            observed = _binomial(4 - before, fresh_hits, now)
            mass = initial * transition * observed
            correct += mass * now
            incorrect += mass * (1 - now)
    return correct, incorrect


def _policy(before, actual, assumed):
    result = [Fraction(0) for _ in range(3)]
    for old_hits in range(before + 1):
        for fresh_hits in range(4 - before + 1):
            args = before, old_hits, fresh_hits
            yes, no = _joint(*args, assumed)
            forecast = yes / (yes + no)
            # The policy may have a misspecified switch rate. Integrate its
            # decisions against the real environment in every case.
            correct, wrong = _joint(*args, actual)
            if forecast >= Fraction(7, 10) - _TOL:
                result[1] += correct
                result[2] += wrong
            elif forecast <= Fraction(3, 10) + _TOL:
                result[1] += wrong
                result[2] += correct
            else:
                result[0] += correct + wrong
    return result


def weights():
    """Return probabilities of skipping, using the true bit or using its opposite."""
    result = np.empty((2, 6, 3), np.float64)
    for i, switch in enumerate((Fraction(1, 50), Fraction(1, 2))):
        result[i, 0] = _policy(3, switch, switch)
        result[i, 1] = _policy(3, switch, Fraction(0))
        result[i, 2] = _policy(4, switch, switch)
        result[i, 3] = _policy(0, switch, switch)
        # The symmetric source prior stays uniform across either boundary.
        result[i, 4] = (0, 0.5, 0.5)
        result[i, 5] = (1, 0, 0)
    return result
