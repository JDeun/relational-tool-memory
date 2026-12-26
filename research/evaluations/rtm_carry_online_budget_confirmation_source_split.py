"""R5641. Preserve the order of two eight-observation halves in the last count."""

from math import prod

import numpy as np
import rtm_carry_online_budget_confirmation_source_unseen as unseen

LENGTHS = (16, 16, 8, 8)
SHAPE = tuple(n + 1 for n in LENGTHS)


def grid():
    """All count quadruples in lexicographic order, latest half varying fastest."""
    return np.indices(SHAPE).reshape(4, -1).T


def _rows(rows):
    rows = np.asarray(rows)
    if (
        rows.ndim != 2
        or rows.shape[1] != 4
        or rows.dtype.kind not in "iu"
        or not ((0 <= rows) & (rows <= LENGTHS)).all()
    ):
        raise ValueError("Expected valid integer counts for four segments")
    return rows.astype(np.intp, copy=False)


def coarse(rows):
    """Lexicographic three-count row indices after forgetting the final split."""
    a, b, c, d = _rows(rows).T
    return (17 * a + b) * 17 + c + d


def _pattern(path):
    """Numbers of high-risk observations in each segment given a low final class."""
    if len(path) > 2:
        raise ValueError("Expected at most two changes")
    first, second, tail = unseen.pattern(path, 0)
    # A boundary b flips positions 1..b, including max(b-40, 0) of the last 8.
    # With two changes only positions between the two boundaries stay flipped.
    last = sum(max(int(b) - 40, 0) * (-1) ** i for i, b in enumerate(reversed(path)))
    return first, second, tail - last, last


def _table(n, q):
    """Conditional count PMF for every possible number of high-risk observations."""
    table = np.empty((n + 1, n + 1))
    for high in range(n + 1):
        pmf = np.ones(1)
        for rate in [q[0]] * (n - high) + [q[1]] * high:
            pmf = np.convolve(pmf, [1 - rate, rate])
        table[high] = pmf
    return table


def distribution(rows, q, paths, weights):
    """Joint P(count quadruple, path, current class) with a uniform current class."""
    rows = _rows(rows)
    if len(rows) != prod(SHAPE) or len(
        np.unique(np.ravel_multi_index(rows.T, SHAPE))
    ) != len(rows):
        raise ValueError("Expected the complete four-count grid once")
    q = np.asarray(q, dtype=float)
    if q.shape != (2,) or not ((0 < q) & (q < 1)).all():
        raise ValueError("Expected two interior mismatch rates")
    paths = tuple(tuple(path) for path in paths)
    weights = np.asarray(weights, dtype=float)
    if (
        len(set(paths)) != len(paths)
        or weights.shape != (len(paths),)
        or not (weights >= 0).all()
        or not abs(weights.sum() - 1) < 1e-12
    ):
        raise ValueError("Expected distinct paths and normalized path weights")
    long, short = _table(16, q), _table(8, q)
    a, b, c, d = rows.T
    # Contiguous rows within each path avoid large grid-by-path intermediates.
    joint = np.empty((len(paths), 2, len(rows)))
    for j, path in enumerate(paths):
        low = _pattern(path)
        for current, (i, k, u, v) in enumerate((low, np.subtract(LENGTHS, low))):
            joint[j, current] = (
                (weights[j] / 2) * long[i, a] * long[k, b] * short[u, c] * short[v, d]
            )
    np.testing.assert_allclose(
        joint.sum(2), np.repeat(weights[:, None] / 2, 2, axis=1), rtol=0, atol=1e-12
    )
    return joint.transpose(2, 0, 1)
