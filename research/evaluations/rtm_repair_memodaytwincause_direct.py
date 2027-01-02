"""R9037. Exact two-regime control for probes of the same monitor on known inputs."""

from fractions import Fraction
from itertools import product

import numpy as np


def tables(high, low):
    """Condition on D = S xor B and two distinct probes T = B xor noise.

    Index both tables by (D0, D1, T0, T1). The first gives P(T0,T1|D0,D1).
    The last axis of the second gives P(B=1) for checked groups 0, 1 and
    fresh unchecked groups whose D equals 0, 1 respectively.
    """
    high, low = Fraction(str(high)), Fraction(str(low))
    if not (0 <= high <= 1 and 0 <= low <= 1):
        raise ValueError("Expected two flip probabilities in [0, 1]")
    same = high * low + (1 - high) * (1 - low)
    if same in (0, 1):
        raise ValueError("Both agreement and disagreement must be possible")

    # D has the same distribution in the two regimes. Even observing every
    # D leaves prior regime odds at one. D=0 has the same fault probability
    # in both, while for D=1 the fault probabilities are complementary.
    matched = high * low / same
    changed = (1 - high) * low / (1 - same)
    priors = ((matched, changed), (matched, 1 - changed))
    likelihood = np.empty((2, 2, 2, 2))
    posterior = np.empty((*likelihood.shape, 4))
    # Exact arithmetic until conversion keeps symmetric 1/2 decisions tied.
    for key in product((0, 1), repeat=4):
        x0, x1, t0, t1 = key
        mass = 0
        faults = [0] * 4
        for p in priors:
            # For each result t, the likelihood given B=t is 9/10.
            a = p[x0] * (9 if t0 else 1)
            b = p[x1] * (9 if t1 else 1)
            z0 = a + (1 - p[x0]) * (1 if t0 else 9)
            z1 = b + (1 - p[x1]) * (1 if t1 else 9)
            weight = z0 * z1
            mass += weight
            faults[0] += a * z1
            faults[1] += b * z0
            faults[2] += weight * p[0]
            faults[3] += weight * p[1]
        likelihood[key] = mass / 200  # 2 regimes and two denominators of 10.
        posterior[key] = [v / mass for v in faults]
    return likelihood, posterior
