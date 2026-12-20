"""Independent R6092–6095 gates for repairs sharing one historical link."""

import numpy as np


def _passes(delta, minimum):
    mean = delta.mean(axis=-1)
    se = delta.std(axis=-1, ddof=1) / np.sqrt(delta.shape[-1])
    return (mean >= minimum) & (mean > 2 * se)


def verify(exact):
    """Evaluate candidate and unique benefit separately for each backbone."""
    exact = np.asarray(exact)
    if exact.shape != (2, 5, 2, 3, 10, 12, 4) or exact.dtype != np.bool_:
        raise ValueError("expected a boolean table of repair outcomes")

    # Positions and cases are repeated observations within a single pair.
    worlds = np.stack(
        [
            exact[:, :, 0, :, block].mean(axis=(-3, -1))
            for block in (slice(0, 1), slice(1, 2), slice(2, 6), slice(6, 10))
        ],
        axis=-2,
    )
    joint = worlds[:, 0, 1]
    propagation = joint - worlds[:, 0, 0]
    candidate = _passes(propagation[:, 1], 0.20) & (
        propagation[:, [0, 2]].mean(axis=-1) >= -0.03
    ).all(axis=1)

    # Equal weight for each of the four worlds before the paired SE across pairs.
    gain = joint[:, None] - worlds[:, 1:, 1]
    better = _passes(gain.mean(axis=2), 0.03)
    safe = (gain.mean(axis=-1) >= -0.03).all(axis=2)
    return {"candidate": candidate, "unique": (better & safe).all(axis=1)}
