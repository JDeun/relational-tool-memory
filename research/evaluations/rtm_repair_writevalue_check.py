"""R7236. Replay three write policies with augmented weighted least squares."""

import numpy as np


def _design(d, a, C):
    d, a, C = (np.asarray(x, dtype=float) for x in (d, a, C))
    if d.shape != a.shape or d.shape != C.shape:
        raise ValueError("Mismatched signal shapes")
    ed = a * (1 - abs(d))
    x = np.stack(
        (np.ones_like(d), abs(d), abs(a), abs(ed), abs(d + ed), d * a), axis=-1
    )
    design = np.concatenate((x, x * (2 * C - 1)[..., None]), axis=-1)
    if not np.isfinite(design).all():
        raise ValueError("Nonfinite features")
    return design.reshape(-1, 12), d.shape


def rebuild(d, a, C, beta):
    """Choose off, d or d+ed, preferring the latter on a near tie."""
    x, shape = _design(d, a, C)
    beta = np.asarray(beta, dtype=float)
    if beta.shape != (3, 12, 2) or not np.isfinite(beta).all():
        raise ValueError("Invalid policy coefficients")
    gains = x @ beta
    scores = np.pad(gains, ((0, 0), (0, 0), (1, 0)))
    eligible = scores >= scores.max(axis=-1, keepdims=True) - 1e-12
    winner = 2 - eligible[..., ::-1].argmax(axis=-1)
    return winner.reshape((3, *shape)).astype(np.int8)


def refit(d, a, C, target, weight):
    """Fit full, confidence-only and query-only models without penalizing intercepts."""
    x, shape = _design(d, a, C)
    y, w = np.asarray(target, dtype=float), np.asarray(weight, dtype=float)
    if (
        y.shape != (*shape, 2)
        or w.shape != shape
        or not np.isfinite(y).all()
        or not np.isfinite(w).all()
        or (w < 0).any()
        or abs(w.sum() - 1) > 1e-12
    ):
        raise ValueError("Expected two finite targets and nonnegative unit-sum weights")
    scale = np.sqrt(w.reshape(-1, 1))
    x = x * scale
    y = y.reshape(-1, 2) * scale
    beta = np.zeros((3, 12, 2))
    for m, columns in enumerate((np.arange(12), [0, 6], np.arange(6))):
        penalty = 0.1 * np.eye(len(columns))[1:]
        lhs = np.vstack((x[:, columns], penalty))
        rhs = np.vstack((y, np.zeros((len(penalty), 2))))
        beta[m, columns] = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return beta
