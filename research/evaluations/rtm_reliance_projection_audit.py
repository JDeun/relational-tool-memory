"""R5955. Independent optimality certificate for each three-coordinate projection."""

import numpy as np


def _array(value, shape):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite real array of shape {shape}")
    return x.astype(np.float64, copy=False)


def check(u, p, cond, projected):
    """Return maximum probability, affine or feasible pairwise KKT violation.

    The caller chooses the numerical tolerance. For a component increase i and
    decrease j, the best step along that segment is the smaller of the feasible
    room and half the positive gradient gap. Zero optimal steps characterize
    the projection: every feasible displacement decomposes into such transfers.
    """
    u = _array(u, (24, 4, 3))
    p = _array(p, (24, 4))[..., None]
    if not ((0 < p) & (p < 1)).all():
        raise ValueError("The projection certificate requires an interior prior")
    cond = _array(cond, (24, 4, 2, 3))
    projected = _array(projected, cond.shape)
    a, b = projected[..., 0, :], projected[..., 1, :]
    x = a - b
    g = x - (cond[..., 0, :] - cond[..., 1, :])

    # Increasing x_i raises a_i at speed 1-p and lowers b_i at speed p.
    # Compute room using the reported conditional probabilities, independently
    # of any box bounds used by the projection solver.
    with np.errstate(over="ignore"):
        increase = np.minimum((1 - a) / (1 - p), b / p)
        decrease = np.minimum(a / (1 - p), (1 - b) / p)
    room = np.minimum(increase[..., :, None], decrease[..., None, :])
    steps = np.minimum(room, (g[..., None, :] - g[..., :, None]) / 2)
    errors = [
        np.max(np.abs(p * a + (1 - p) * b - u)),
        np.max(np.abs(u.sum(-1) + p[..., 0] - 2)),
        np.max(np.abs(x.sum(-1) + 1)),
        np.max(steps, initial=0.0),
    ]
    for v in (u, cond, projected):
        errors.extend([-np.min(v), np.max(v) - 1])
    for v in (cond, projected):
        errors.append(np.max(np.abs(v.sum(-1) - [1, 2])))
    return float(max(errors))
