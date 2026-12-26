"""Independent sign decomposition of the common-state repair cost floor."""

import numpy as np


def bounds(normal, mass):
    """Return total minimum cost, normal orientation, and first-field decisions."""
    normal, mass = np.asarray(normal), np.asarray(mass)
    if (
        normal.ndim != 2
        or normal.shape[-1] != 2
        or not normal.size
        or mass.ndim < 2
        or mass.shape[-2] != 2
        or not mass.size
        or normal.dtype.kind not in "fiu"
        or mass.dtype.kind not in "fiu"
    ):
        raise ValueError("Expected nonempty row/fault and orientation/state masses")
    normal = normal.astype(np.float64, copy=False)
    mass = mass.astype(np.float64, copy=False)
    for x, total in ((normal, 1.0), (mass, 0.75)):
        if not ((x >= 0) & (x <= 1)).all() or not np.allclose(
            x.sum(axis=(-2, -1)), total, rtol=0, atol=1e-11
        ):
            raise ValueError("Invalid or unnormalized joint probabilities")

    # Exchanging the fault columns negates each row's signed evidence.
    # The first-field advantage is therefore an outer product. Its absolute
    # sum factors, so the cost does not require building the two risk tables.
    row = normal[:, 1] - normal[:, 0]
    state = mass[..., 0, :] - mass[..., 1, :]
    direction = state >= 0
    request = (
        (direction[..., None, :] == (row[:, None] >= 0))
        | (row[:, None] == 0)
        | (state[..., None, :] == 0)
    )
    separation = np.abs(row).sum() * np.abs(state).sum(axis=-1)
    floor = 0.25 * 0.14 + 0.5 * (0.75 - separation)
    return floor, direction, request
