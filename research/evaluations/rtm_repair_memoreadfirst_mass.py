"""Condition the historical sum16 rule distribution on one observed reply."""

import numpy as np
from rtm_repair_memopair_support import table


def weights(sim, observed, choice, reply):
    """Return normalized candidate probabilities in negative/positive axis order."""
    sim, observed, choice, reply = map(np.asarray, (sim, observed, choice, reply))
    if (
        sim.ndim != 2
        or sim.shape[1] != 80
        or sim.dtype != np.float64
        or not np.isfinite(sim).all()
        or (np.abs(sim) > 1.0 + 1e-12).any()
    ):
        raise ValueError("Expected finite float64 cosines to 80 records")
    n = len(sim)
    if (
        observed.shape != (n, 80, 8)
        or observed.dtype.kind not in "iu"
        or not np.isin(observed, (0, 1)).all()
    ):
        raise ValueError("Expected binary historical outcomes in canonical order")
    for values, bound in ((choice, 8), (reply, 2)):
        if (
            values.shape != (n,)
            or values.dtype.kind not in "iu"
            or ((values < 0) | (values >= bound)).any()
        ):
            raise ValueError(
                "Expected one canonical state and one binary reply per query"
            )

    rules = table()
    cost = np.count_nonzero(observed[:, :, None] != rules, axis=-1)
    tied = cost == cost.min(axis=2, keepdims=True)
    votes = tied / tied.sum(axis=2, keepdims=True)
    # Subtracting a common similarity per query cancels after normalization.
    kernel = np.exp(16.0 * (sim - sim.max(axis=1, keepdims=True)))
    support = (kernel[:, None] @ votes)[:, 0]
    # Apply the current reply once to the pooled prior.
    support[rules[:, choice].T != reply[:, None]] = 0
    total = support.sum(axis=1, keepdims=True)
    if (total == 0).any():
        raise ValueError("No historical support for the observed reply")
    return support / total
