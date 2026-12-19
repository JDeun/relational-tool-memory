"""Limit a proposed probability change to an intersection of Brier sublevel sets."""

import numpy as np


def project_revision(reference, proposal, low, high):
    c, x, u, v = np.broadcast_arrays(
        *(np.asarray(z, dtype=float) for z in (reference, proposal, low, high))
    )
    if not all(((z >= -1e-10) & (z <= 1 + 1e-10)).all() for z in (c, x, u, v)):
        raise ValueError("Invalid probability")
    # (z-c)(z+c-2s) <= 0 for every mean s between u and v.
    left = np.maximum(0, np.minimum(c, 2 * np.maximum(u, v) - c))
    right = np.minimum(1, np.maximum(c, 2 * np.minimum(u, v) - c))
    if (left > right + 1e-14).any():
        raise ValueError("Invalid interval")
    return np.clip(x, left, right)
