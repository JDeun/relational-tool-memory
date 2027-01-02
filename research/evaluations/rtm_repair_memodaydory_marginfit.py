"""Squared hinge-loss correction on the same scalar or rank-four Dory tangent."""

import numpy as np
from rtm_repair_memodaydory_fit import solve

LOSSES = ("ridge", "margin")
PATHS = ("directX", "directZ", "rtm")


def positive_solve(h, target):
    """Minimize 0.5 a' h a - target' a on the nonnegative orthant.

    On each face solve the unconstrained equations. Walk to the first
    boundary if the solution would cross it, then recompute on that face.
    """
    n = len(target)
    if (
        not n
        or h.shape != (n, n)
        or target.shape != (n,)
        or not np.isfinite(h).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Expected a finite square system")
    np.testing.assert_allclose(h, h.T, rtol=1e-12, atol=1e-12)
    np.linalg.cholesky(h)
    a = np.zeros(n)
    active = np.zeros(n, bool)
    tol = 1e-11 * max(1, float(abs(target).max()))
    for _ in range(10 * n * n + 10):
        gap = target - h @ a
        if not (gap[~active] > tol).any():
            if (a < 0).any() or (abs(gap[active]) > tol).any():
                raise ArithmeticError("Nonnegative solution failed complementarity")
            return a
        active[np.argmax(np.where(active, -np.inf, gap))] = True
        for _ in range(n + 1):
            idx = np.ix_(active, active)
            b = np.zeros(n)
            b[active] = np.linalg.solve(h[idx], target[active])
            boundary = active & (b <= 0)
            if not boundary.any():
                a = b
                break
            hit = np.flatnonzero(boundary)
            denom = a[hit] - b[hit]
            step = np.divide(a[hit], denom, out=np.zeros_like(denom), where=denom > 0)
            stop = hit[step.argmin()]
            a += step.min() * (b - a)
            a[stop] = 0
            a[a < 0] = 0
            active &= a > 0
        else:
            raise ArithmeticError("Stalled face search")
    raise ArithmeticError("Active set failed to converge")


def fit(x, base, y, gradient, loss):
    x, b, y = (np.asarray(v, dtype=np.float64) for v in (x, base, y))
    n = len(x)
    if (
        x.ndim != 2
        or not x.shape[1]
        or b.shape != (n,)
        or y.shape != (n,)
        or not np.isin(y, [0, 1]).all()
        or not n
        or loss not in LOSSES
        or not np.isfinite(x).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid training design")
    if gradient is not None and (
        gradient.ndim != 2
        or len(gradient) != n
        or min(gradient.shape) < 4
        or not np.isfinite(gradient).all()
    ):
        raise ValueError("Expected rank-four gradient inputs")
    sign = 2 * y - 1
    if loss == "ridge":
        w, v, _ = solve(x, 2 * sign - b, gradient)
        return w, v
    if gradient is None:
        g = np.ones((n, 1))
        basis = np.eye(1)
    else:
        jac = gradient.astype(np.float64)
        vals, u = np.linalg.eigh(jac @ jac.T)
        if vals[-4] <= 0:
            raise ValueError("Singular training gradients")
        basis = (u[:, -4:].T @ jac) / np.sqrt(vals[-4:, None])
        g = jac @ basis.T
    scale = 0.1 * np.mean((g * g).sum(1))
    directed = g * sign[:, None]
    h = (x @ x.T) * (directed @ directed.T) + scale * np.eye(n)
    alpha = positive_solve(h, 2 - sign * b)
    w = x.T @ (directed * alpha[:, None])
    residual = 2 - sign * (b + ((x @ w) * g).sum(1))
    np.testing.assert_allclose(
        np.maximum(residual, 0), scale * alpha, rtol=1e-9, atol=1e-9
    )
    return w.astype(np.float32), basis.astype(np.float32)
