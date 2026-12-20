"""R5599. Redistribute part of a frozen policy's intercept across six forecasts."""

import numpy as np

from research.runtime import rtm_hypothesis_trust as policy

DIM = policy.DIM - 13
K = policy.ACTIONS


def basis(view):
    """Keep only the signed extra features, with combined mass at most 1/2."""
    x = np.asarray(view)
    if x.ndim == 0:
        raise ValueError("Expected a feature vector")
    return policy.basis(x)[..., 13:]


def _simplex(x):
    if (
        not np.isfinite(x).all()
        or (x < 0).any()
        or not np.allclose(x.sum(-1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Expected probability rows")


def apply(pi, d, c, psi, z):
    """Reallocate d times the extra mass, leaving the other contributions intact."""
    pi, d, c, psi, z = (np.asarray(a, dtype=float) for a in (pi, d, c, psi, z))
    if (
        pi.shape != (*d.shape, K)
        or c.shape not in ((K,), pi.shape)
        or psi.shape[:-1] != d.shape
        or psi.ndim != d.ndim + 1
        or not psi.shape[-1]
        or z.shape not in ((psi.shape[-1], K), (*psi.shape, K))
    ):
        raise ValueError("Misaligned intercepts, features or action rows")
    for x in (pi, c, z):
        _simplex(x)
    if (
        not ((d >= 0) & (d <= 1)).all()
        or not (psi >= 0).all()
        or (psi.sum(-1) > 0.5 + 1e-12).any()
        or (pi + 1e-12 < d[..., None] * c).any()
    ):
        raise ValueError("Invalid feature mass or missing intercept contribution")
    # Subtract before mixing so zero features or all Z_j = c restore pi exactly.
    delta = np.einsum("...j,...jk->...k", psi, z - c[..., None, :])
    result = pi + d[..., None] * delta
    _simplex(result)
    return result


def solve(gram, rhs, c, penalty, *, limit=4096, tol=1e-6):
    """Solve the centered quadratic on a product of simplices.

    Gram and rhs operate on (Z - c)[:, 1:]. The ridge term uses all six
    coordinates. The gap bounds objective suboptimality by the tangent plane.
    """
    gram, rhs, c = (np.asarray(a, dtype=float) for a in (gram, rhs, c))
    if (
        rhs.ndim != 2
        or rhs.shape[1] != K - 1
        or gram.shape != (rhs.size, rhs.size)
        or c.shape != (K,)
        or not np.isfinite(gram).all()
        or not np.isfinite(rhs).all()
        or not np.isfinite(penalty)
        or penalty <= 0
        or not isinstance(limit, (int, np.integer))
        or limit < 1
        or not np.isfinite(tol)
        or tol < 0
    ):
        raise ValueError("Invalid centered quadratic")
    _simplex(c)
    x = np.broadcast_to(c, (len(rhs), K)).copy()
    if not rhs.any():
        return x, 0.0, 0
    h = (gram + gram.T) * 0.5
    lip = float(np.abs(h).sum(1).max()) + penalty
    momentum = (np.sqrt(lip) - np.sqrt(penalty)) / (np.sqrt(lip) + np.sqrt(penalty))

    def gradient(rows):
        diff = rows - c
        grad = penalty * diff
        grad[:, 1:] += (h @ diff[:, 1:].ravel()).reshape(rhs.shape) - rhs
        return grad

    y = x
    for it in range(1, limit + 1):
        nxt = policy.project(y - gradient(y) / lip)
        y = nxt + momentum * (nxt - x)
        x = nxt
        if it % 8 == 0 or it == limit:
            grad = 2 * gradient(x)
            gap = float(((grad - grad.min(1, keepdims=True)) * x).sum())
            if gap <= tol:
                break
    _simplex(x)
    return x, gap, it
