"""R7218. Reconstruct the joint probability that both retained labels are correct."""

import numpy as np

_SIGNS = np.array(((1, 1), (-1, -1), (-1, 1), (1, -1)))
_PATH = (17, 4, 2, 2, 2, 16)


def _validate(q, estimate, calls, state):
    for x, shape in ((q, (4, 16)), (estimate, (17,))):
        if (
            x.shape != shape
            or x.dtype.kind not in "fiu"
            or not np.isfinite(x).all()
            or ((x < 0) | (x > 1)).any()
        ):
            raise ValueError("Expected finite probabilities in the unit interval")
    for x, levels in ((calls, 3), (state, 4)):
        if (
            x.shape != _PATH
            or x.dtype.kind not in "iu"
            or not np.isin(x, range(levels)).all()
        ):
            raise ValueError("Invalid number of calls or corrected state")
    # The decision to start precedes either reply. The stopping decision
    # and a single-call edit precede the second reply.
    skip = calls == 0
    if (
        (skip != skip[:, :, :, :1, :1]).any()
        or (calls != calls[:, :, :, :, :1]).any()
        or (skip & (state != np.arange(4)[None, :, None, None, None, None])).any()
        or ((calls == 1) & (state != state[:, :, :, :, :1])).any()
    ):
        raise ValueError(
            "Update depends on an unobserved reply or edits an unchecked pair"
        )


def rebuild(q, estimate, calls, state):
    """Return posterior mass of the correction actually chosen on each path."""
    q, estimate, calls, state = map(np.asarray, (q, estimate, calls, state))
    _validate(q, estimate, calls, state)
    result = np.empty(_PATH)
    for n in (0, 1, 2):
        paths = np.nonzero(calls == n)
        k, w, v, b, t, slot = paths
        p = q[w, slot].astype(float)
        prior = np.column_stack((7 * p, p, 1 - p, 1 - p))
        mass = prior
        if n >= 1:
            r = _SIGNS[w, v] * (1 - 2 * b)
            hit = _SIGNS[:, v].T == r[:, None]
            first = np.where(hit, 4, 1)
            mass = prior * first
        if n == 2:
            s = _SIGNS[w, 1 - v] * (1 - 2 * t)
            other = _SIGNS[:, 1 - v].T == s[:, None]
            c = estimate[k, None].astype(float)
            # Counts out of 25 under independent and copied errors.
            independent = first * np.where(other, 4, 1)
            copied = 5 * first * (hit == other)
            likelihood = (1 - c) * independent + c * copied
            # At c=1 the two surviving hypotheses share the same factor
            # p or 1-p. Cancel it even when that factor is exactly zero.
            mass = np.where(c == 1, np.array([7, 1, 1, 1]), prior) * likelihood

        # Recover the relative edit from the original and final sign pair.
        # Its posterior mass is the chance that both final signs are correct.
        chosen = _SIGNS[w] * _SIGNS[state[paths]]
        selected = (chosen[:, None, :] == _SIGNS).all(axis=-1)
        result[paths] = mass[selected] / mass.sum(axis=-1)
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError("Invalid posterior confidence")
    return result
