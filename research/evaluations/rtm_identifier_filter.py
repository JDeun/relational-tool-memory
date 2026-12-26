"""Predict the next identifier reversal from six ordered audits."""

from itertools import product

import numpy as np

_LENGTH = 6
_FLIP = np.array([0.05, 0.5, 0.95], dtype=np.float64)
_EMISSION = np.stack((_FLIP[::-1], _FLIP))
_TRANSITION = np.full((3, 3), 0.1, dtype=np.float64)
np.fill_diagonal(_TRANSITION, 0.8)


def grid():
    """All six-bit histories from 000000 to 111111, oldest observation first."""
    return np.array(list(product((0, 1), repeat=_LENGTH)), dtype=np.uint8)


def posterior(history):
    """Return each history's likelihood and the state and flip forecasts at step 7.

    The first bit is emitted by the uniformly distributed initial state. Each
    update includes a transition, including the one after the final observation.
    """
    bits = np.asarray(history)
    if (
        bits.shape[-1:] != (_LENGTH,)
        or bits.dtype.kind not in "buif"
        or not ((bits == 0) | (bits == 1)).all()
    ):
        raise ValueError("Expected six binary observations on the last axis")

    shape = bits.shape[:-1]
    state = np.full((*shape, 3), 1.0 / 3, dtype=np.float64)
    mass = np.ones(shape, dtype=np.float64)
    for bit in np.moveaxis(bits.astype(np.intp, copy=False), -1, 0):
        joint = state * _EMISSION[bit]
        evidence = joint.sum(axis=-1)
        mass *= evidence
        state = (joint / evidence[..., None]) @ _TRANSITION
    return {"mass": mass, "state": state, "q": np.asarray(state @ _FLIP)}
