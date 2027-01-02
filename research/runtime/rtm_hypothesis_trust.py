"""Learned hypothesis weights shared by the two observed RTM writes."""

import numpy as np

from research.runtime.rtm_write_trust import WIDTH

DIM = 1 + 2 * (WIDTH - 1)
ACTIONS = 6


def basis(x):
    if x.shape[-1] != WIDTH or not (x[..., 0] == 1).all() or not np.isfinite(x).all():
        raise ValueError("Need finite features and a constant")

    def split(t, scale):
        z = np.concatenate([t.clip(min=0), (-t).clip(min=0)], axis=-1)
        return scale * z / np.maximum(1.0, z.sum(-1, keepdims=True))

    z = np.concatenate([split(x[..., 1:7], 0.25), split(x[..., 7:], 0.5)], axis=-1)
    return np.concatenate((1 - z.sum(-1, keepdims=True), z), axis=-1)


def project(x):
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Need a matrix of finite coordinates")
    v = -np.sort(-x, axis=1)
    slope = (np.cumsum(v, axis=1) - 1) / np.arange(1, x.shape[1] + 1)
    return np.maximum(0.0, x - slope.max(axis=1, keepdims=True))


def solve(gram, rhs, penalty, *, limit=4096, tol=1e-6):
    # The anchor has zero movement. Its coefficient is implicit in the Gram matrix.
    n = len(rhs)
    if gram.shape != (5 * n, 5 * n) or rhs.shape != (n, 5) or penalty <= 0 or limit < 1:
        raise ValueError("Invalid quadratic")
    h = (gram + gram.T) * 0.5
    seed = np.zeros((n, 6))
    seed[:, 0] = 1
    x = seed.copy()
    z = x.copy()
    lip = float(np.abs(h).sum(1).max()) + penalty
    momentum = (np.sqrt(lip) - np.sqrt(penalty)) / (np.sqrt(lip) + np.sqrt(penalty))

    def gradient(q):
        out = penalty * (q - seed)
        out[:, 1:] += (h @ q[:, 1:].ravel()).reshape(n, 5) - rhs
        return out

    for it in range(1, limit + 1):
        nxt = project(z - gradient(z) / lip)
        z = nxt + momentum * (nxt - x)
        x = nxt
        if it % 8 == 0 or it == limit:
            grad = 2 * gradient(x)
            gap = float(((grad - grad.min(1, keepdims=True)) * x).sum())
            if gap <= tol:
                break
    np.testing.assert_allclose(x.sum(1), 1, atol=1e-12, rtol=0)
    return x, gap, it


def aggregate(stats, features, g, b):
    # Each feature-row action column has five free coordinates plus the anchor.
    # Multiply only active columns of the zero-padded design.
    phi = features.reshape(-1, DIM)
    live = np.flatnonzero(phi.any(0))
    u = phi[:, live]
    h, q = stats
    q[live] += u.T @ b[:, 1:]
    ids = 5 * live
    for r in range(5):
        for c in range(r + 1):
            block = u.T @ (u * g[:, r + 1, c + 1, None])
            h[np.ix_(ids + r, ids + c)] += block
            if c != r:
                h[np.ix_(ids + c, ids + r)] += block.T


def mix(phi, coef):
    if (
        phi.shape[-1] != DIM
        or coef.shape != (DIM, ACTIONS)
        or (coef < 0).any()
        or (phi < 0).any()
    ):
        raise ValueError("Invalid mixture features or weights")
    out = phi @ coef
    np.testing.assert_allclose(out.sum(-1), 1, rtol=0, atol=1e-12)
    return out
