"""R5635. Count likelihoods for changes inside the three observation segments."""

from functools import cache
from itertools import combinations, pairwise
from math import comb

import numpy as np

TEST = ((), (8,), (24,), (40,), (8, 40))
PRIOR = np.array([1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6])


def pattern(boundaries, current):
    """Return the three high-risk sample counts. Boundary b follows sample b."""
    edges = tuple(boundaries)
    if (
        not isinstance(current, (int, np.integer))
        or isinstance(current, bool)
        or current not in (0, 1)
        or any(
            not isinstance(b, (int, np.integer))
            or isinstance(b, bool)
            or not 1 <= b <= 47
            for b in edges
        )
        or any(b >= c for b, c in pairwise(edges))
    ):
        raise ValueError("Expected a binary class and increasing internal boundaries")
    # A change flips every preceding observation. A boundary after position
    # b therefore affects the first b samples, not the next one.
    kinds = np.full(48, current, dtype=np.int8)
    for b in edges:
        kinds[:b] ^= 1
    return tuple(kinds.reshape(3, 16).sum(1).tolist())


def _inputs(grid, q):
    grid, q = np.asarray(grid), np.asarray(q, dtype=float)
    if (
        grid.shape != (17**3, 3)
        or grid.dtype.kind not in "iu"
        or not ((0 <= grid) & (grid <= 16)).all()
        or len(np.unique(grid @ [289, 17, 1])) != len(grid)
    ):
        raise ValueError("Expected the complete three-segment count grid once")
    if q.shape != (2,) or not ((0 < q) & (q < 1)).all():
        raise ValueError("Expected two interior mismatch rates")

    def pmf(m, prob):
        return [comb(m, k) * prob**k * (1 - prob) ** (m - k) for k in range(m + 1)]

    # Conditional on a path, segment counts are sums of two independent
    # binomials. The order of high and low samples inside a segment is hidden.
    table = np.array([np.convolve(pmf(16 - h, q[0]), pmf(h, q[1])) for h in range(17)])
    np.testing.assert_allclose(table.sum(1), 1, rtol=0, atol=1e-13)
    return grid, table


def distribution(grid, q, paths, weights):
    """Joint probability of the three counts, path and uniform current class."""
    grid, table = _inputs(grid, q)
    paths = tuple(tuple(path) for path in paths)
    weights = np.asarray(weights, dtype=float)
    if (
        len(set(paths)) != len(paths)
        or weights.shape != (len(paths),)
        or not (weights >= 0).all()
        or not abs(weights.sum() - 1) < 1e-12
    ):
        raise ValueError("Expected distinct paths and normalized path weights")
    joint = np.empty((len(grid), len(paths), 2))
    for j, path in enumerate(paths):
        for current in (0, 1):
            h = np.asarray(pattern(path, current))
            joint[:, j, current] = (weights[j] / 2) * table[h, grid].prod(1)
    np.testing.assert_allclose(
        joint.sum(0), np.repeat(weights[:, None] / 2, 2, axis=1), rtol=0, atol=1e-12
    )
    return joint


@cache
def _path_weights():
    """Pool paths with identical conditional count laws for current class low."""
    weight = np.zeros((17, 17, 17))
    for changes in (0, 1, 2):
        prior = 1 / (3 * comb(47, changes))
        for path in combinations(range(1, 48), changes):
            weight[pattern(path, 0)] += prior
    np.testing.assert_allclose(weight.sum(), 1, rtol=0, atol=1e-13)
    weight.setflags(write=False)
    return weight


def robust(grid, q):
    """P(current high) under uniform change count and uniform positions given count."""
    grid, table = _inputs(grid, q)
    weight = _path_weights()
    # Switching the current class complements all three high-position counts.
    # Contract one segment at a time, avoiding a grid-by-path intermediate.
    low, high = [
        np.einsum("ijk,ia,jb,kc->abc", prior, table, table, table, optimize=True)
        for prior in (weight, weight[::-1, ::-1, ::-1])
    ]
    np.testing.assert_allclose([low.sum(), high.sum()], 1, rtol=0, atol=1e-12)
    if not (low + high > 0).all():
        raise ArithmeticError("Unresolved grid likelihood")
    return (high / (low + high))[tuple(grid.T)]
