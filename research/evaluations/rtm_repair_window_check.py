"""R6164–69. Independent Bernoulli recurrence and exact inspection decisions."""

from fractions import Fraction
from math import prod
from numbers import Integral

import numpy as np
from rtm_repair_bridge_oracle import distribution


def _latent(percent):
    """Return disagreement mass and joint mass of agreement and a wrong decision."""
    disagree = failed = Fraction(0)
    for history, (mass, reliable) in distribution(percent).items():
        left, right = prod(history[:3]), prod(history[3:])
        if left != right:
            disagree += mass
        else:
            failed += mass * (1 - reliable if left == 1 else reliable)
    return disagree, failed


def _purchase(window, laws):
    # The two equal priors and binomial multiplicity cancel. Include the
    # probability of today's agreement exactly once in the denominator.
    decisions = []
    for count in range(window + 1):
        failure = evidence = Fraction(0)
        for d, joint_failure in laws:
            likelihood = d**count * (1 - d) ** (window - count)
            failure += likelihood * joint_failure
            evidence += likelihood * (1 - d)
        decisions.append(failure > Fraction(7, 50) * evidence)
    return decisions


def _recurrence(window, laws):
    # Each factor is (1-d) + d*x, with d chosen for that past request.
    # Include 128 warm-up rows in the calendar, never the current request.
    calendar = np.empty((2, 512))
    for order in range(2):
        initial, alternate = float(laws[order][0]), float(laws[1 - order][0])
        calendar[order] = initial
        calendar[order, 256:384] = alternate
    coefficients = np.ones((2, 384, 1))
    for lag in range(1, window + 1):
        d = calendar[:, 128 - lag : 512 - lag, None]
        shifted = coefficients * d
        coefficients = np.pad(coefficients * (1 - d), ((0, 0), (0, 0), (0, 1)))
        coefficients[..., 1:] += shifted
    return coefficients


def verify(window, pmf, buy):
    """Check both schedules and return the largest absolute PMF error."""
    if (
        not isinstance(window, Integral)
        or isinstance(window, bool)
        or not 1 <= window <= 128
    ):
        raise ValueError("Window must fit within the 128 warm-up records")
    window = int(window)
    pmf, buy = np.asarray(pmf), np.asarray(buy)
    if (
        pmf.shape != (2, 384, window + 1)
        or pmf.dtype.kind != "f"
        or not ((pmf >= 0) & (pmf <= 1)).all()
        or np.max(np.abs(pmf.sum(-1) - 1)) > 1e-12
    ):
        raise ValueError("Invalid disagreement count distribution")
    if buy.shape != (window + 1,) or buy.dtype.kind != "b":
        raise ValueError("Expected a Boolean agreement decision for every count")

    laws = (_latent(5), _latent(12))
    if not np.array_equal(buy, _purchase(window, laws)):
        raise ValueError("Incorrect conditional agreement inspection decision")
    error = float(np.max(np.abs(pmf - _recurrence(window, laws))))
    if error > 1e-12:
        raise ValueError(f"Prior-window distribution differs by {error}")
    return error
