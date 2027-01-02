"""R8136. Direct conditional log-loss replay for the two recorder populations."""

from itertools import product

import numpy as np

# Each row conditions on an orientation. Columns are (flag, mismatch) in
# lexicographic order. The fair-flag factor cancels in calibration odds.
_LIKELIHOOD = np.array([[15, 1, 9, 7], [9, 7, 15, 1]]) / 16


def _events():
    """P(flags, reports, state | orientation), grouped by the 16 observations."""
    event = np.empty((2, 16, 4))
    for f, g, y, z, a, b in product((0, 1), repeat=6):
        obs = 8 * f + 4 * g + 2 * y + z
        prior = (3 if a == 0 else 1) * (3 if b == 0 else 1) / 16
        first = _LIKELIHOOD[:, 2 * f + (a ^ y)]
        second = _LIKELIHOOD[:, 2 * g + (b ^ z)]
        event[:, obs, 2 * a + b] = prior * first * second / 4
    return event


_JOINT = _events()


def _calibrate(counts):
    # Per-recorder likelihood given each orientation, without the factors
    # shared by both hypotheses (uniform flags and multinomial coefficients).
    evidence = (_LIKELIHOOD ** counts[:, :, None, :]).prod(-1)
    individual = evidence.mean(axis=2).prod(axis=1)
    shared = evidence.prod(axis=1)
    marginal = np.column_stack((individual, shared.mean(axis=1)))
    if (marginal <= 0).any():
        raise ValueError("Calibration likelihood out of range")
    weight = marginal / marginal.sum(axis=1, keepdims=True)
    single = evidence[:, 0, 1] / evidence[:, 0].sum(axis=1)
    pooled = shared[:, 1] / shared.sum(axis=1)
    return weight, np.column_stack((single, pooled))


def _risk(weight, orientation):
    # Mix orientations only after multiplying both reports' likelihoods.
    prob = orientation[..., None, None]
    joint = (1 - prob) * _JOINT[0] + prob * _JOINT[1]
    mixture = (weight[..., None, None] * joint).sum(axis=1, keepdims=True)
    oracle = joint / joint.sum(axis=-1, keepdims=True)
    hidden = mixture / mixture.sum(axis=-1, keepdims=True)
    regret = (joint * np.log(oracle / hidden)).sum(axis=(2, 3))
    return 2 * weight * np.maximum(0, regret)


def replay(counts):
    """Return calibration beliefs and weighted independent/shared excess losses."""
    counts = np.asarray(counts)
    if (
        counts.ndim != 3
        or counts.shape[1:] != (8, 4)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
    ):
        raise ValueError("Expected nonnegative integer counts of shape (n, 8, 4)")
    beliefs = np.empty((len(counts), 3), np.float64)
    risks = np.empty((len(counts), 2), np.float64)
    for start in range(0, len(counts), 4096):
        rows = slice(start, start + 4096)
        weight, orientation = _calibrate(counts[rows])
        beliefs[rows, 0] = weight[:, 1]
        beliefs[rows, 1:] = orientation
        risks[rows] = _risk(weight, orientation)
    return beliefs, risks
