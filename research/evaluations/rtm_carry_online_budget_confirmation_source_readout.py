"""R5645. Fit a logit readout to frozen states or matched count features."""

import numpy as np

PENALTY = 1e-6
LENGTHS = (32, 8, 8)


def fit(states, counts, probs):
    """Return eight ridge coefficients and an unpenalized intercept.

    Zero-frequency rows contribute neither states nor target probabilities to
    the fit. Centering uses the same empirical weights as the regression.
    """
    states, counts, probs = map(np.asarray, (states, counts, probs))
    if (
        states.ndim != 2
        or states.shape[1] != 8
        or counts.shape != (len(states),)
        or probs.shape != counts.shape
        or counts.dtype.kind not in "iuf"
        or not np.isfinite(counts).all()
        or not ((counts >= 0) & (counts == np.floor(counts))).all()
        or not (counts > 0).any()
    ):
        raise ValueError(
            "Expected eight states and nonnegative row counts with positive mass"
        )
    used = counts > 0
    x = states[used].astype(np.float64, copy=False)
    target = probs[used].astype(np.float64, copy=False)
    if not np.isfinite(x).all() or not ((0 < target) & (target < 1)).all():
        raise ValueError("Training rows require finite states and interior targets")
    weight = counts[used].astype(np.float64)
    weight /= weight.sum()
    y = np.log(target) - np.log1p(-target)
    xbar, ybar = weight @ x, weight @ y
    centered = x - xbar
    gram = centered.T @ (weight[:, None] * centered)
    rhs = centered.T @ (weight * (y - ybar))
    w = np.linalg.solve(gram + PENALTY * np.eye(8), rhs)
    return np.append(w, ybar - xbar @ w)


def predict(states, theta):
    """Apply a fitted readout, avoiding overflow for large negative logits."""
    x, theta = np.asarray(states, dtype=np.float64), np.asarray(theta, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] != 8
        or theta.shape != (9,)
        or not np.isfinite(x).all()
        or not np.isfinite(theta).all()
    ):
        raise ValueError(
            "Expected finite states with eight columns and nine coefficients"
        )
    z = x @ theta[:8] + theta[8]
    with np.errstate(under="ignore"):
        t = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0, t) / (1 + t)


def raw_features(grid):
    """Eight count features on the 32, 8, 8 layout in fixed column order."""
    grid = np.asarray(grid)
    if (
        grid.ndim != 2
        or grid.shape[1] != 3
        or grid.dtype.kind not in "iuf"
        or not ((0 <= grid) & (grid <= LENGTHS) & (grid == np.floor(grid))).all()
    ):
        raise ValueError("Expected integer mismatch counts within each segment")
    u = 4 * (grid.astype(np.float64, copy=False) / LENGTHS - 0.2)
    return np.column_stack((u, u**2, u[:, :1] * u[:, 1:]))
