"""R5658. Three changes inside the observation segments and paired reply counts."""

from math import comb, prod

import numpy as np

LENGTHS = (32, 8, 8)
SHAPE = (33, 9, 9)
ROWS = prod(SHAPE)
HISTORIES = 128
CHECKS = 256


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def signature(path):
    """High-risk counts given a low final class. A flip follows observation b."""
    path = tuple(path)
    if len(path) != 3 or not all(_integer(b) for b in path):
        raise ValueError("Expected three integer boundaries")
    a, b, c = map(int, path)
    if not (0 < a < 32 < b < 40 < c < 48):
        raise ValueError("Expected one change strictly inside each segment")
    return a, 40 - b, c - 40


def mirror(path):
    """Reflect each change within its segment to complement the signature."""
    a, b, c = signature(path)
    return 32 - a, 32 + b, 48 - c


def _rates(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (2,) or not ((q > 0) & (q < 1)).all():
        raise ValueError("Expected two interior reply rates")
    return q


def _binomial(n, p):
    return [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def law(grid, paths, q):
    """P(row, path, current class) on a complete grid, with six equal priors."""
    grid = np.asarray(grid)
    q = _rates(q)
    paths = tuple(tuple(path) for path in paths)
    if (
        grid.shape != (ROWS, 3)
        or grid.dtype.kind not in "iu"
        or not ((0 <= grid) & (grid <= LENGTHS)).all()
        or len(np.unique(np.ravel_multi_index(grid.T, SHAPE))) != ROWS
        or len(paths) != 3
        or len(set(paths)) != 3
    ):
        raise ValueError("Expected all count rows once and three distinct paths")
    joint = np.full((ROWS, 3, 2), 1 / 6)
    for j, path in enumerate(paths):
        low = signature(path)
        for current, high in enumerate((low, np.subtract(LENGTHS, low))):
            for col, n in enumerate(LENGTHS):
                h = int(high[col])
                pmf = np.convolve(_binomial(n - h, q[0]), _binomial(h, q[1]))
                joint[:, j, current] *= pmf[grid[:, col]]
    np.testing.assert_allclose(joint.sum(0), 1 / 6, rtol=0, atol=1e-12)
    return joint


def sample(joint, q, env, noise, r, *, run=5658):
    """Draw 128 (row, check count) pairs. The latent class is never returned."""
    joint = np.asarray(joint, dtype=np.float64)
    q = _rates(q)
    if (
        run not in (5658, 5662)
        or joint.shape != (ROWS, 3, 2)
        or not (joint >= 0).all()
        or not (abs(joint.sum((0, 1)) - 0.5) < 1e-12).all()
        or not all(_integer(x) for x in (env, noise, r))
        or env not in (0, 1)
        or noise not in (0, 1)
        or r not in range(64)
    ):
        raise ValueError(
            "Expected a balanced law and valid environment, noise and repeat"
        )
    rng = np.random.default_rng(np.random.SeedSequence([run, env, noise, r]))
    y = rng.integers(0, 2, HISTORIES)
    weights = joint.sum(1)
    rows = np.empty(HISTORIES, dtype=np.int64)
    for cls in (0, 1):
        take = y == cls
        p = weights[:, cls]
        rows[take] = rng.choice(ROWS, size=int(take.sum()), p=p / p.sum())
    reply = q[y]
    if noise:
        # A single latent rate is shared by all replies for this history.
        reply = rng.beta(99 * reply, 99 * (1 - reply))
    k = rng.binomial(CHECKS, reply)
    return np.column_stack((rows, k)).astype(np.int64, copy=False)
