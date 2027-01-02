"""Ridge fit and independent audit of a symmetric layer-42 relation probe."""

import numpy as np

_FLOOR = 1e-12
_EPS = np.finfo(np.float64).eps


def features(x):
    """Map two endpoints to their unit sum, absolute contrast, gap and bias."""
    if (
        type(x) is not np.ndarray
        or x.ndim != 3
        or not len(x)
        or x.shape[1] != 2
        or not x.shape[2]
        or x.dtype != np.float32
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite nonempty FP32 endpoint pairs")
    a, b = x.astype(np.float64).transpose(1, 0, 2)

    def norm(rows):
        return np.linalg.norm(rows, axis=1, keepdims=True)

    total, delta = a + b, abs(a - b)
    length = norm(delta)
    gap = 4 * length / np.maximum(norm(a) + norm(b), _FLOOR)
    return np.concatenate(
        (
            total / np.maximum(norm(total), _FLOOR),
            delta / np.maximum(length, _FLOOR),
            gap,
            np.ones_like(gap),
        ),
        axis=1,
    )


def _data(x, y):
    phi = features(x)
    if (
        type(y) is not np.ndarray
        or y.dtype != np.int8
        or y.shape != (len(phi),)
        or not ((y == -1) | (y == 1)).all()
    ):
        raise ValueError("Expected one signed int8 relation per pair")
    return phi, y.astype(np.float64)


def _residual(phi, target, solution):
    # The Hessian of the half-squared ridge objective is I + Phi.T @ Phi.
    # Its smallest eigenvalue is at least one, so in exact arithmetic this
    # gradient norm also bounds the solution error. Check before rounding.
    error = phi @ solution - target
    gradient = phi.T @ error + solution
    residual = np.linalg.norm(gradient)
    scale = np.linalg.norm(phi) * np.linalg.norm(error) + np.linalg.norm(solution)
    if not np.isfinite(residual) or residual > 64 * _EPS * max(phi.shape) * max(
        1.0, scale
    ):
        raise ValueError("Excessive unrounded ridge residual")
    return residual


def _dual(phi, target):
    gram = phi @ phi.T
    gram += np.eye(len(phi))
    try:
        solution = phi.T @ np.linalg.solve(gram, target)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Failed to solve dual ridge system") from exc
    _residual(phi, target, solution)
    return solution.astype(np.float32)


def fit(x, y):
    """Return FP32 dual ridge coefficients with penalty one on every term."""
    return _dual(*_data(x, y))


def _audit_weight(phi, target, weight):
    # Use the rectangular design directly, independently of the dual solve.
    try:
        u, s, vt = np.linalg.svd(phi, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Failed to decompose the relation features") from exc
    reference = vt.T @ ((s / (1 + s * s)) * (u.T @ target))
    residual = _residual(phi, target, reference)
    # Allow FP64 solver noise near zero and FP32 rounding boundaries. Compare
    # the rounded endpoints of the allowance, not an arbitrary FP32 atol.
    slack = residual + 64 * _EPS * (len(phi) + np.sqrt(phi.shape[1])) * np.linalg.norm(
        target
    )
    low, high = ((reference + sign * slack).astype(np.float32) for sign in (-1, 1))
    if (weight < low).any() or (weight > high).any() or weight[~phi.any(axis=0)].any():
        raise ValueError("Incorrect FP32 ridge coefficients")


def verify(x, y, weight):
    """Validate the supplied fit by thin SVD and unrounded stationarity."""
    phi, target = _data(x, y)
    if (
        type(weight) is not np.ndarray
        or weight.shape != (phi.shape[1],)
        or weight.dtype != np.float32
        or not np.isfinite(weight).all()
    ):
        raise ValueError("Expected a finite FP32 coefficient vector")
    _audit_weight(phi, target, weight)
    return True


def audit(x, y, group):
    """Return raw FP64 out-of-situation scores, in the original row order.

    Each scenario has four observations. Apply the |score| >= 0.25 decision
    rule only after recording these unthresholded scores.
    """
    phi, target = _data(x, y)
    if (
        type(group) is not np.ndarray
        or group.shape != (len(phi),)
        or group.dtype != np.int64
    ):
        raise ValueError("Expected an int64 scenario identifier per row")
    groups, counts = np.unique(group, return_counts=True)
    if len(groups) < 2 or (counts != 4).any():
        raise ValueError("Expected at least two groups of four rows each")
    scores = np.empty(len(phi), np.float64)
    for key in groups:
        held = group == key
        train, labels = phi[~held], target[~held]
        weight = _dual(train, labels)
        _audit_weight(train, labels, weight)
        scores[held] = phi[held] @ weight.astype(np.float64)
    return scores
