"""Update a shared forecast using evidence for two possible fault durations."""

import numpy as np


def choices(fixed, first, odds_delta, long, short, weights):
    """All inputs refer to a single prefix, after the second reply is available."""
    if not (
        fixed.ndim == 1
        and fixed.shape == first.shape == odds_delta.shape
        and long.shape == short.shape == weights.shape == (2, len(first))
        and all(
            np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all()
            for x in (fixed, first, long, short, weights)
        )
        and np.isfinite(odds_delta).all()
        and np.allclose(first, long[0], rtol=0, atol=1e-10)
    ):
        raise ValueError("Inconsistent duration forecasts")
    q1, q2 = weights
    g1, g2 = short - long

    def update(a, b):
        return np.clip(fixed + (b * g2 - a * g1), 0, 1)

    return np.stack(
        (
            update(q1, q2),
            update(q1, q1),
            update(0.5, 0.5),
            update(1.0, 1.0),
            fixed,
            first + odds_delta,
            first,
            long[1] + q2 * g2,
        )
    )
