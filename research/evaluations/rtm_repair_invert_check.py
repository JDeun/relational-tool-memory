"""R6179–84. Independent 64-request orientation and inspection cost audit."""

from numbers import Integral

import numpy as np


def _counts(n, agree):
    """Propagate agreement counts one independent purchase at a time."""
    mass = np.ones(1)
    for _ in range(n):
        next_mass = np.zeros(len(mass) + 1)
        next_mass[1:] += mass * agree
        next_mass[:-1] += mass * (1 - agree)
        mass = next_mass
    return mass


def _expected(p, joint, prefix, reverse):
    # The verifier votes for the first field on (fault, flip) = (1,0) or (0,1).
    vote_first = joint[:, 1, 0] + joint[:, 0, 1]
    vote_second = joint[:, 0, 0] + joint[:, 1, 1]
    agree = np.where(p >= 0.5, vote_first, vote_second).sum()
    counts = _counts(prefix, np.clip(agree, 0.0, 1.0))

    # The orientation estimate sees only the count, never the actual agreement rate.
    fault = joint.sum(axis=2)
    checked_failure = joint[:, :, 1].sum(axis=1)
    share = prefix / 64
    failure = share * checked_failure.sum()
    purchase = share
    wrong_direction = 0.0
    for k, mass in enumerate(counts):
        normal = 37**k * 13 ** (prefix - k)
        inverted = 13**k * 37 ** (prefix - k)
        w = normal / (normal + inverted)
        if (normal < inverted) != reverse:
            wrong_direction += mass
        first = w * p + (1 - w) * (1 - p)
        buy = np.maximum(first, 1 - first) < 0.86
        unverified_failure = np.where(first >= 0.5, fault[:, 0], fault[:, 1])
        failure += (
            mass
            * (1 - share)
            * np.where(buy, checked_failure, unverified_failure).sum()
        )
        purchase += mass * (1 - share) * fault[buy].sum()
    return failure, purchase, failure + 0.04 * purchase, wrong_direction


def verify(prob, weight, values, prefix):
    """Return maximum absolute error for normal and inverted whole-block metrics."""
    if (
        not isinstance(prefix, Integral)
        or isinstance(prefix, bool)
        or not 0 <= prefix <= 64
    ):
        raise ValueError("Invalid number of initial inspections")
    prob, weight, values = (
        np.asarray(x, dtype=np.float64) for x in (prob, weight, values)
    )
    if (
        prob.ndim != 1
        or not prob.size
        or not ((prob >= 0) & (prob <= 1)).all()
        or weight.shape != (prob.size, 2, 2)
        or not np.isfinite(weight).all()
        or (weight < 0).any()
        or abs(weight.sum() - 1) > 1e-12
        or values.shape != (2, 4)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid reader probabilities, joint mass or block metrics")
    expected = np.array(
        [
            _expected(prob, weight, int(prefix), False),
            _expected(prob, weight[:, ::-1, :], int(prefix), True),
        ]
    )
    discrepancy = float(np.max(np.abs(expected - values)))
    if discrepancy > 1e-11:
        raise ValueError(
            f"Inconsistent orientation metrics, maximum error {discrepancy}"
        )
    return discrepancy
