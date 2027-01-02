"""Choose an admissible correction by worst-case excess Brier loss."""

import numpy as np


def minimax_revision(q, r, u, v):
    """Minimize regret against the best admissible forecast for each hypothesis.

    The interval spans q through r. For a fixed forecast x the regret is the
    maximum of affine functions of the unknown Bernoulli mean, one for each
    admissible rival. It is convex in the mean and maximized at an endpoint.
    For low <= high the projections a,b are ordered. Between a and b the
    two endpoint regrets respectively rise and fall. Equating them yields
    a + (b-a) * ((high-a) - (b-a)/2) / (high-low).
    """
    q, r, u, v = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (q, r, u, v))
    )
    if not all(((x >= -1e-10) & (x <= 1 + 1e-10)).all() for x in (q, r, u, v)):
        raise ValueError("Expected binary probabilities")
    lo, hi = np.minimum(q, r), np.maximum(q, r)
    low, high = np.minimum(u, v), np.maximum(u, v)
    a, b = np.clip(low, lo, hi), np.clip(high, lo, hi)
    frac = np.divide(
        (high - a) - (b - a) / 2, high - low, out=np.zeros_like(a), where=high > low
    )
    return np.clip(a + (b - a) * frac, a, b)
