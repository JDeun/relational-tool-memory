"""Fresh dual-ridge verification of deleted or relabeled training rows."""

import numpy as np


def _labels(v, n):
    return (
        type(v) is np.ndarray
        and v.shape == (n,)
        and v.dtype == np.float64
        and ((v == -1) | (v == 1)).all()
    )


def _solve(x, y):
    n, d = x.shape
    if not n:
        return np.zeros(d, np.float64), 0.0, 0.0
    # Solve the edited problem independently. The largest square matrix
    # has one row per retained example, irrespective of the feature width.
    gram = x @ x.T + np.eye(n)
    if not np.isfinite(gram).all():
        raise ValueError("Nonfinite dual system")
    w = x.T @ np.linalg.solve(gram, y)
    gradient = x.T @ (x @ w - y) + w
    residual = float(np.linalg.norm(gradient))

    # Absolute-product bound on rounding the two matrix-vector products
    # and two additions in the gradient. Use machine epsilon conservatively
    # in place of the half-epsilon unit roundoff.
    absolute = abs(x)
    scale = np.linalg.norm(absolute.T @ (absolute @ abs(w) + abs(y)) + abs(w))
    factor = (d + n + 2) * np.finfo(np.float64).eps
    noise = factor / (1 - factor) * scale
    if not np.isfinite(residual + noise) or residual > 64 * noise:
        raise ValueError("Unreliable fresh ridge solution")
    # The Hessian I + X.T X has minimum eigenvalue at least one. Two
    # unrounded solutions with gradient norms <= residual + noise are
    # therefore at most twice that far apart in Euclidean norm.
    return w, residual, 2 * (residual + noise)


def _distance(w, candidate):
    # Midpoints delimit each coordinate's FP32 rounding interval. Include
    # both endpoints to tolerate ties reached from either side in FP64.
    with np.errstate(over="ignore", under="ignore"):
        previous = np.nextafter(candidate, np.float32(-np.inf)).astype(np.float64)
        following = np.nextafter(candidate, np.float32(np.inf)).astype(np.float64)
    low, high = (previous + candidate) / 2, (following + candidate) / 2
    outside = np.maximum(0, np.maximum(low - w, w - high))
    return np.linalg.norm(outside)


def verify(x, y, rows, values, candidate):
    """Audit an FP32 fit after deleting rows or replacing their labels.

    Return the maximum coefficient error from the fresh FP64 solution,
    its unrounded gradient norm and the number of differing FP32 bit patterns.
    """
    if (
        type(x) is not np.ndarray
        or x.ndim != 2
        or not x.size
        or x.dtype != np.float64
        or not np.isfinite(x).all()
        or not _labels(y, len(x))
        or type(rows) is not np.ndarray
        or rows.ndim != 1
        or rows.dtype != np.int64
        or (rows < 0).any()
        or (rows >= len(x)).any()
        or (rows[1:] <= rows[:-1]).any()
        or (values is not None and not _labels(values, len(rows)))
        or type(candidate) is not np.ndarray
        or candidate.shape != (x.shape[1],)
        or candidate.dtype != np.float32
        or not np.isfinite(candidate).all()
    ):
        raise ValueError("Invalid design, labels, row selection or coefficient vector")
    if values is None:
        keep = np.ones(len(x), dtype=np.bool_)
        keep[rows] = False
        x, y = x[keep], y[keep]
    else:
        y = y.copy()
        y[rows] = values
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            w, residual, tolerance = _solve(x, y)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("Cannot verify the edited ridge problem") from exc
    if _distance(w, candidate) > tolerance:
        raise ValueError("Candidate lies outside the ridge rounding allowance")
    fresh = w.astype(np.float32)
    return {
        "maxError": float(abs(w - candidate).max()),
        "residual": residual,
        "different": int(
            np.count_nonzero(fresh.view(np.uint32) != candidate.view(np.uint32))
        ),
    }
