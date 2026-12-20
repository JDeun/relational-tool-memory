"""Tools for balanced reading, leave-one-implementation-out calibration and purchase."""

import numpy as np


def unit(x):
    x = np.asarray(x, dtype=float)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def ridge(train, held):
    """Training displays correct A then correct B; held rows retain presented order."""
    if (
        train.ndim != 3
        or train.shape[1] != 2
        or train.shape[1:] != held.shape[1:]
        or not len(train)
        or not np.isfinite(train).all()
        or not np.isfinite(held).all()
    ):
        raise ValueError("Missing paired features")
    x = unit(train).reshape(2 * len(train), -1)
    targets = np.tile([1.0, -1.0], len(train))
    coef = np.linalg.solve(x @ x.T + np.eye(len(x)), targets)
    return unit(held) @ (x.T @ coef)


def purchase(prob, seed=583801):
    if prob.ndim != 2 or prob.shape[1] != 48 or not ((prob >= 0) & (prob <= 1)).all():
        raise ValueError("Expected probabilities on the new 48 questions")
    ranks = np.random.default_rng(seed).permutation(48)
    out = np.zeros_like(prob, dtype=bool)
    for i, row in enumerate(prob):
        out[i, np.lexsort((ranks, np.abs(row - 0.5)))[:12]] = True
    return out


def cost(prob, truth, mask, reply):
    if (
        prob.ndim != 2
        or prob.shape != mask.shape
        or mask.shape != reply.shape
        or truth.shape != (48,)
        or prob.shape[1] != 48
        or mask.dtype != bool
        or not (mask.sum(1) == 12).all()
        or not ((prob >= 0) & (prob <= 1)).all()
        or not np.isin(truth, [0, 1]).all()
        or not np.array_equal(reply, np.where(mask, truth, 2))
    ):
        raise ValueError("Wrong budget, invalid prediction or unavailable answer")
    return np.where(mask, 0.04, (prob - truth) ** 2)


def balanced(scores):
    return (scores[..., 0] - scores[..., 1]) / 2


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def calibrate(scores, y):
    grid = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    if (
        scores.shape != (64, 2)
        or y.shape != (64,)
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Development-only calibration")
    p = sigmoid(grid[:, None] * balanced(scores)[None, :])
    loss = ((p - y) ** 2).mean(1)
    return grid[np.argmin(loss)], loss


def cross_predict(x, y):
    if x.shape[:2] != (112, 2) or y.shape != (64,) or not np.isin(y, [0, 1]).all():
        raise ValueError("Only 16 development tool labels are permitted")
    train = x[:64].copy()
    train[y == 0] = train[y == 0, ::-1]
    groups = np.arange(64) // 4
    held = ridge(train, x[64:])
    scores = np.empty((64, 2))
    for j in range(16):
        mask = groups == j
        scores[mask] = ridge(train[~mask], x[:64][mask])
    return np.concatenate((scores, held))
