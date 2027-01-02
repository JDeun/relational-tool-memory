"""Rank-one causal alignment on a frozen set of training histories."""

from itertools import product

import numpy as np


def exchanges(h, axis):
    d = []
    t = []
    bit = (2, 1)[axis]
    for g, i in product(range(len(h)), range(4)):
        x = h[g, i]
        for source in (g, g ^ 1):
            d.append(h[source, 3 - i] - x)
            t.append(h[g, i ^ bit] - x)
    return np.asarray(d), np.asarray(t)


def align(h):
    """Minimize sum ||t-uu'd||² over unit u, not over arbitrary linear maps."""
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 3 or h.shape[1] != 4 or not len(h) or len(h) % 2:
        raise ValueError("expected pairs of groups with four states")
    x = h.reshape(-1, h.shape[-1])
    centered = x - x.mean(0)
    _, s, v = np.linalg.svd(centered, full_matrices=False)
    basis = v[s > 1e-10 * s.max()].T
    if basis.shape[1] == 0:
        raise ValueError("constant records")
    z = (h - x.mean(0)) @ basis
    directions = []
    stats = []
    for axis in (0, 1):
        d, t = exchanges(z, axis)
        cross = t.T @ d
        eigen, vectors = np.linalg.eigh(cross + cross.T - d.T @ d)
        u = basis @ vectors[:, -1]
        directions.append(u)
        all_d, all_t = exchanges(h, axis)
        norm2 = np.square(all_t).sum()
        error = np.square(all_t - np.outer(all_d @ u, u)).sum()
        if not np.isclose(norm2 - error, eigen[-1], atol=1e-7):
            raise ArithmeticError("loss and eigenvalue disagree")
        stats.append(
            {
                "leading": float(eigen[-1]),
                "train_reduction": float(1 - error / norm2) if norm2 else None,
            }
        )
    u = np.stack(directions)
    return u, {
        "axes": stats,
        "abs_cosine": float(abs(u[0] @ u[1])),
        "rank": basis.shape[1],
    }


def replace(x, y, u):
    """One unit direction per row, with no access to ground truth."""
    return x + np.sum((y - x) * u, axis=-1, keepdims=True) * u


def anonymous_pairs(x, rng):
    """Compare the three possible pairings by squared midpoint separation."""
    decisions = []
    for group in x:
        perm = rng.permutation(4)
        a, b, c, d = group[perm]
        diff = np.array([(a + b) - (c + d), (a + c) - (b + d), (a + d) - (b + c)])
        cost = np.sum(diff**2, axis=1)
        best = np.flatnonzero(np.isclose(cost, cost.min(), rtol=1e-10, atol=1e-12))
        decisions.append(bool(len(best) == 1 and perm[0] ^ perm[1 + best[0]] == 3))
    return decisions


class Readout:
    def __init__(self, states, labels):
        x = np.asarray(states, dtype=np.float64)
        self.mean = x.mean(0)
        x = x - self.mean
        self.scale = np.sqrt((x * x).sum() / len(x))
        if not self.scale > 0:
            raise ValueError("constant records")
        x = x / self.scale
        y = np.eye(4)[np.asarray(labels)].reshape(len(x), 8)
        self.bias = y.mean(0)
        self.w = x.T @ np.linalg.solve(x @ x.T + np.eye(len(x)) * 0.01, y - self.bias)

    def scores(self, x):
        return ((x - self.mean) / self.scale @ self.w + self.bias).reshape(-1, 2, 4)

    def __call__(self, x):
        return self.scores(x).argmax(-1)
