"""Fixed-prefix cost reference for the 128-request direction schedules."""

import numpy as np


def _rates(x, shape):
    values = np.asarray(x)
    if (
        values.shape != shape
        or values.dtype.kind not in "fiub"
        or not ((values >= 0) & (values <= 1)).all()
    ):
        raise ValueError(f"Expected finite probabilities of shape {shape}")
    return values.astype(np.float64, copy=False)


def baseline(world, prefix_match, suffix):
    """Return error, inspection probability and total cost by time, seed and model."""
    world = np.asarray(world)
    if (
        world.ndim != 2
        or world.shape[0] == 0
        or world.shape[1] != 128
        or world.dtype.kind not in "iub"
        or not ((world == 0) | (world == 1)).all()
        or not (world[:, :12] == world[:, :1]).all()
    ):
        raise ValueError("Expected binary schedules with a constant 12-request prefix")
    world = world.astype(np.intp, copy=False)
    p = _rates(prefix_match, (2, 2, 2))
    risk = _rates(suffix, (2, 2, 2, 13, 2))

    # For each initial direction, the posterior count distribution stays
    # fixed for all 116 later requests, regardless of the actual transitions.
    mass = np.zeros((*p.shape, 13))
    mass[..., 0] = 1
    for _ in range(12):
        matches = mass * p[..., None]
        mass *= 1 - p[..., None]
        mass[..., 1:] += matches[..., :-1]

    # The first two axes of the lookup table are initial and current direction.
    table = np.einsum("ismk,dsmkr->idsmr", mass, risk)
    result = np.empty((*world.shape, 2, 2, 3))
    result[:, :12, ..., :2] = (0.1, 1.0)
    result[:, 12:, ..., :2] = table[world[:, :1], world[:, 12:]]
    result[..., 2] = result[..., 0] + 0.04 * result[..., 1]
    return result
