"""Train-only linear controls for matched scope notices."""

import numpy as np


def _logistic(features, y):
    dev = features[:48]
    center = dev.mean(axis=0)
    scale = dev.std(axis=0).clip(min=1e-8)
    design = np.column_stack((np.ones(len(features)), (features - center) / scale))
    x = design[:48]
    penalty = np.diag([0.0] + [1.0] * 5)
    coef = np.zeros(6)
    for _ in range(20):
        p = 1 / (1 + np.exp(-(x @ coef)))
        grad = x.T @ (p - y) + penalty @ coef
        hessian = (x.T * (p * (1 - p))) @ x + penalty
        coef -= np.linalg.solve(hessian, grad)
    return {
        "logistic": design[48:] @ coef,
        "logisticMean": center,
        "logisticScale": scale,
        "logisticCoef": coef,
    }


def _ridge(hidden, y):
    focus, exclude = (hidden[:, j, 0] - hidden[:, j, 1] for j in (0, 1))
    rows = np.concatenate((focus, exclude, focus - exclude), axis=1)
    center = rows[:48].mean(axis=0)
    # Avoid amplifying roundoff when every training row is identical.
    constant = np.ptp(rows[:48], axis=0) == 0
    center[constant] = rows[0, constant]
    rows -= center
    scale = np.sqrt(np.square(rows[:48]).sum(axis=1).mean())
    if scale == 0:
        scale = 1.0
    rows /= scale
    x = rows[:48]
    intercept = y.mean()
    dual = np.linalg.solve(x @ x.T + np.eye(48), y - intercept)
    coef = x.T @ dual
    return {
        "ridge": rows[48:] @ coef + intercept,
        "ridgeMean": center,
        "ridgeScale": np.asarray(scale),
        "ridgeCoef": np.r_[intercept, coef],
        "ridgeDual": dual,
    }


def fit(features, hidden, train):
    """Fit on rows 0–47 and return held margins favoring topic zero plus fit arrays."""
    features, hidden, train = map(np.asarray, (features, hidden, train))
    if (
        features.shape != (96, 5)
        or hidden.ndim != 4
        or hidden.shape[:3] != (96, 2, 2)
        or not hidden.shape[3]
        or train.shape != (48,)
        or train.dtype.kind not in "biuf"
        or not ((train == 0) | (train == 1)).all()
        or any(
            x.dtype.kind not in "iuf" or not np.isfinite(x).all()
            for x in (features, hidden)
        )
    ):
        raise ValueError(
            "Expected finite feature and hidden rows and 48 binary training topics"
        )
    y = train.astype(np.float64)
    results = _logistic(features.astype(np.float64, copy=False), 1 - y)
    results.update(_ridge(hidden.astype(np.float64, copy=False), 1 - 2 * y))
    if not all(np.isfinite(x).all() for x in results.values()):
        raise ValueError("Nonfinite fitted controls")
    return results
