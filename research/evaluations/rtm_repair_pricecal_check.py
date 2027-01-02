"""R7221. Exact trusted-pair likelihoods and posterior means on the quarter grid."""

from fractions import Fraction
from math import comb

import numpy as np

_SIZES = (0, 1, 2, 4, 8, 16)


def calibrate():
    """Return P(K=k | N, c) and E[c | N, K=k], with zeros beyond k=N."""
    mass = np.zeros((len(_SIZES), 5, 17), dtype=np.float64)
    estimate = np.zeros((len(_SIZES), 17), dtype=np.float64)
    # At c=j/4 there are 2*(4-j) mismatching outcomes out of 25.
    for i, n in enumerate(_SIZES):
        for k in range(n + 1):
            counts = [
                comb(n, k) * mismatches**k * (25 - mismatches) ** (n - k)
                for mismatches in (8, 6, 4, 2, 0)
            ]
            mass[i, :, k] = [float(Fraction(count, 25**n)) for count in counts]
            # Equal prior masses and the common likelihood denominator cancel.
            weighted = sum(j * count for j, count in enumerate(counts))
            estimate[i, k] = float(Fraction(weighted, 4 * sum(counts)))
    return mass, estimate
