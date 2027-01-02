"""R7161. Exact calibration replay by enumeration of the latent binary events."""

from fractions import Fraction
from itertools import product

import numpy as np

_SIGNS = ((1, 1), (-1, -1), (-1, 1), (1, -1))
_PRIORS = (
    (7, 1, 1, 1),
    (10, 0, 0, 0),
    (8, 0, 1, 1),
    (5, 3, 1, 1),
    (0, 0, 5, 5),
)
_GRID = tuple(Fraction(i, 4) for i in range(5))
_ERROR = (Fraction(4, 5), Fraction(1, 5))


def joint(prior, c):
    """Probabilities of the two observed matches in ++, --, -+, +- order."""
    prior = tuple(Fraction(str(x)) for x in prior)
    c = Fraction(str(c))
    if len(prior) != 4 or sum(prior) != 1 or min(prior) < 0 or not 0 <= c <= 1:
        raise ValueError("Invalid historical distribution or persistence")
    answer = [Fraction(0)] * 4
    for (a, b), weight in zip(_SIGNS, prior, strict=True):
        # A fresh second noise bit is drawn even when persistence overrides it.
        for first, copy, fresh in product((0, 1), repeat=3):
            second = first if copy else fresh
            observation = (a * (1 - 2 * first), b * (1 - 2 * second))
            mass = weight * _ERROR[first] * (c if copy else 1 - c) * _ERROR[fresh]
            answer[_SIGNS.index(observation)] += mass
    return tuple(answer)


def _distribution(prior, c):
    pp, nn, np_, pn = joint(prior, c)
    trial = (pp + nn, np_ + pn)
    counts = [Fraction(1)]
    for _ in range(16):
        updated = [Fraction(0)] * (len(counts) + 1)
        for k, weight in enumerate(counts):
            for bit, p in enumerate(trial):
                updated[k + bit] += weight * p
        counts = updated
    return counts


def _infer(likelihood):
    # Equal grid priors cancel. The first exact maximum has the smallest c.
    total = sum(likelihood)
    posterior = tuple(x / total for x in likelihood)
    estimate = sum(c * p for c, p in zip(_GRID, posterior, strict=True))
    return posterior, estimate, posterior.index(max(posterior))


def reference():
    """Return float64 arrays after all probabilities, losses and ties are exact."""
    mass = np.empty((2, 5, 5, 17), object)
    posterior = np.empty((2, 17, 5), object)
    estimate = np.empty((2, 17), object)
    mse = np.empty((2, 5, 5), object)
    by_true = np.full((2, 5, 5, 5), Fraction(0), dtype=object)
    for monitor in range(2):
        for i, weights in enumerate(_PRIORS):
            distribution = _PRIORS[1] if monitor else weights
            prior = tuple(Fraction(w, 10) for w in distribution)
            for j, c in enumerate(_GRID):
                mass[monitor, i, j] = _distribution(prior, c)
        # The monitor always uses its primary reference distribution, even
        # when measuring calibration against a different history distribution.
        for k in range(17):
            likelihood = mass[monitor, 0, :, k]
            posterior[monitor, k], estimate[monitor, k], best = _infer(likelihood)
            by_true[monitor, :, :, best] += mass[monitor, :, :, k]
        for i, j in np.ndindex(5, 5):
            mse[monitor, i, j] = sum(
                p * (estimate[monitor, k] - _GRID[j]) ** 2
                for k, p in enumerate(mass[monitor, i, j])
            )
    return {
        "mass": mass.astype(float),
        "estimate": estimate.astype(float),
        "posterior": posterior.astype(float),
        "mse": mse.astype(float),
        "byTrue": by_true.astype(float),
        "fixedMse": np.array([(c - Fraction(1, 2)) ** 2 for c in _GRID], float),
    }
