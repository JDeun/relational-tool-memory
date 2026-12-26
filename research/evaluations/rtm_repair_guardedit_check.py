"""R7200. Independent replay of the label-wise conservative correction rules."""

import numpy as np
from rtm_repair_stopaudit_check import _CODE, _EPS, _FLIP

_LEVELS = np.arange(5) / 4
_THRESHOLDS = np.array([0, 0.75, 0.90])


def _changes(q, copy, v, r, s):
    """Derive the two marginal edits at each copy probability and slot."""
    # Joint error counts in units of 1/25. Copying moves four counts
    # from each off-diagonal into the corresponding diagonal.
    first = _FLIP[:, v] ^ r
    second = _FLIP[:, 1 - v] ^ s
    base = np.array([[16, 4], [4, 1]])[first, second]
    likelihood = base + copy[:, None] * np.where(first == second, 4, -4)
    prior_factor = np.stack((q, q, 1 - q, 1 - q), axis=-1)
    # At c=1 the same orientation factor multiplies both surviving
    # hypotheses. Cancel it even for a zero-probability orientation.
    factor = np.where(copy[:, None, None] == 1, 1, prior_factor)
    mass = factor * likelihood[:, None, :] * np.array([7, 1, 1, 1])
    keep = mass @ (1 - _FLIP) / mass.sum(-1, keepdims=True)
    return keep < 0.5 - _EPS


def rebuild(q, posterior):
    """Return absolute states for the original and two guarded rules."""
    q = np.asarray(q, dtype=float)
    posterior = np.asarray(posterior, dtype=float)
    for x, shape in ((q, (4, 16)), (posterior, (17, 5))):
        if x.shape != shape or not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
            raise ValueError(f"Expected probabilities of shape {shape}")
    if (np.abs(posterior.sum(1) - 1) > _EPS).any():
        raise ValueError("Calibration probabilities must sum to one")

    means = posterior @ _LEVELS
    all_c = np.concatenate((means, _LEVELS))
    state = np.empty((17, 4, 2, 2, 2, 3, 16), dtype=np.int8)
    for w, v, b, t in np.ndindex(4, 2, 2, 2):
        r = _FLIP[w, v] ^ b
        s = _FLIP[w, 1 - v] ^ t
        changes = _changes(q[w], all_c, v, r, s)
        # Weight the five hard edit decisions by calibration alone.
        # The two replies enter each decision, never the support weights.
        support = np.einsum("kc,csj->ksj", posterior, changes[17:])
        allowed = support[:, None] >= _THRESHOLDS[None, :, None, None] - _EPS
        final = _FLIP[w] ^ (changes[:17, None] & allowed)
        state[:, w, v, b, t] = _CODE[final[..., 0], final[..., 1]]
    return state
