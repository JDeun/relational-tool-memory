"""Least-squares updates with full, soft, or one-sided protection."""

import numpy as np

ATOL = 1e-12
RTOL = 1e-10
RIDGE = 1e-6


def _array(value, ndim, name):
    data = np.asarray(value, dtype=np.float64)
    if data.ndim != ndim or not np.isfinite(data).all():
        raise ValueError(f"{name} must be a finite {ndim}-dimensional array")
    return data


def _tolerance(matrix):
    return max(ATOL, RTOL * np.linalg.norm(matrix))


def basis(directions):
    """Return an orthonormal row basis of the numerically supported subspace."""
    rows = _array(directions, 2, "directions")
    _, s, vt = np.linalg.svd(rows, full_matrices=False)
    return vt[s > _tolerance(rows)]


def _remove(x, b):
    # Apply the orthogonal projector without constructing a d by d matrix.
    return x - (x @ b.T) @ b


def _least_squares(x, e, tol):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    keep = s > tol
    return vt[keep].T @ ((u[:, keep].T @ e) / s[keep])


def update(features, errors, directions, mode):
    """Return a float64 parameter increment for scalar linear predictions.

    Shapes are (m,d), (m,), (k,d). A conflict reference points in the
    desired direction of a parameter step, not the gradient of a loss.
    Numerical rank uses max(1e-12, 1e-10 times the original Frobenius norm).
    """
    x = _array(features, 2, "features")
    e = _array(errors, 1, "errors")
    m, d = x.shape
    rows = np.asarray(directions, dtype=np.float64)
    if rows.shape == (0,):
        rows = rows.reshape(0, d)
    rows = _array(rows, 2, "directions")
    if not d or len(e) != m or rows.shape[1] != d:
        raise ValueError("expected shapes (m,d), (m,), (k,d) with d positive")

    if mode == "ridge":
        a = np.vstack((x, rows))
        target = np.concatenate((e, np.zeros(len(rows))))
        gram = a @ a.T
        return a.T @ np.linalg.solve(gram + RIDGE * np.eye(len(a)), target)

    tol = _tolerance(x)
    if mode == "project":
        b = basis(rows)
        if len(b) == d:
            return np.zeros(d)
        # FP has row space in the allowed subspace. Its pseudoinverse
        # therefore gives the minimum-norm feasible least-squares solution.
        # Reproject to remove residual roundoff along protected directions.
        return _remove(_least_squares(_remove(x, b), e, tol), b)
    if mode == "plain":
        return _least_squares(x, e, tol)
    if mode == "conflict":
        if len(rows) != 1:
            raise ValueError("conflict requires one reference direction")
        step = _least_squares(x, e, tol)
        ref = rows[0]
        dot = ref @ step
        norm = np.linalg.norm(ref)
        if dot < 0 and norm > ATOL:
            step = step - (dot / norm) * (ref / norm)
        return step
    raise ValueError(f"unknown update mode {mode!r}")
