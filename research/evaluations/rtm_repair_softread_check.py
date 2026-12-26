"""Independent reconstruction of four absolute archive probabilities on each path."""

import numpy as np

_PAIR = np.array(((1, 1), (-1, -1), (-1, 1), (1, -1)))
_PATH = (17, 4, 2, 2, 2, 16)


def _validate(q, estimate, matches, calls, state):
    for x, shape in ((q, (4, 16)), (estimate, (17,))):
        if (
            x.shape != shape
            or x.dtype.kind not in "fiu"
            or not ((0 <= x) & (x <= 1)).all()
        ):
            raise ValueError("Expected finite probabilities in the unit interval")
    if (
        matches.shape != (4, 2, 2, 16)
        or matches.dtype.kind not in "fiu"
        or not np.isin(matches, (-1, 1)).all()
    ):
        raise ValueError("Invalid inspection signs")
    for x, levels in ((calls, 3), (state, 4)):
        if (
            x.shape != _PATH
            or x.dtype.kind not in "iu"
            or not np.isin(x, range(levels)).all()
        ):
            raise ValueError("Invalid inspection count or retained state")
    skip = calls == 0
    if (
        (skip != skip[:, :, :, :1, :1]).any()
        or (calls != calls[:, :, :, :, :1]).any()
        or ((calls == 1) & (state != state[:, :, :, :, :1])).any()
        or (skip & (state != np.arange(4)[None, :, None, None, None, None])).any()
    ):
        raise ValueError("Unpurchased observation or edit without inspection")


def reconstruct(q, estimate, matches, calls, state):
    """Infer all four absolute states. The selected edit only checks path validity."""
    q, estimate, matches, calls, state = map(
        np.asarray, (q, estimate, matches, calls, state)
    )
    _validate(q, estimate, matches, calls, state)
    out = np.empty((*_PATH, 4))
    # For each initial row and absolute candidate, derive the implied edit.
    relative = _PAIR[:, None, :] * _PAIR[None, :, :]
    changed = (relative < 0).sum(-1)
    for n in (0, 1, 2):
        paths = np.nonzero(calls == n)
        k, w, v, b, t, slot = paths
        p = q[w, slot, None].astype(float)
        weight = np.where(changed[w] == 0, 7.0, 1.0)
        scale = np.where(changed[w] == 1, 1 - p, p)
        if n:
            first = relative[w, :, v] != matches[w, v, b, slot, None]
            if n == 1:
                weight *= np.where(first, 1, 4)
            else:
                second = relative[w, :, 1 - v] != matches[w, 1 - v, t, slot, None]
                c = estimate[k, None].astype(float)
                # Joint error probabilities times 25, indexed by the number
                # of errors. Either specific single error has weight 4(1-c).
                errors = first.astype(int) + second
                weight *= np.choose(errors, (16 + 4 * c, 4 * (1 - c), 1 + 4 * c))
                # With perfectly copied errors all possible worlds share one
                # prior factor. Cancel it to define the q=0 and q=1 limits.
                scale[c[:, 0] == 1] = 1
        mass = weight * scale
        out[paths] = mass / mass.sum(-1, keepdims=True)
    return out
