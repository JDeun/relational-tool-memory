"""R5647. Direct 32, 8, 8 count prediction with a broad change-time prior."""

from functools import cache
from itertools import combinations
from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_split as split

SHAPE = (33, 9, 9)


def _signature(path):
    """High-risk counts given a low final class and up to two flips."""
    if not path:
        return (0, 0, 0)
    # One flip marks the prefix high. Two mark only the interval between flips.
    left, right = (0, path[0]) if len(path) == 1 else path
    return tuple(
        max(0, min(right, stop) - max(left, start))
        for start, stop in ((0, 32), (32, 40), (40, 48))
    )


@cache
def _prior():
    """Pool all 1 + 47 + 1081 schedules by their conditional count laws."""
    mass = np.zeros(SHAPE)
    for changes in range(3):
        weight = 1 / (3 * comb(47, changes))
        for path in combinations(range(1, 48), changes):
            mass[_signature(path)] += weight
    np.testing.assert_allclose(mass.sum(), 1, rtol=0, atol=1e-13)
    mass.setflags(write=False)
    return mass


def _conditional(mass, q):
    """Return P(counts | current class), contracting one segment at a time."""
    long, short = split._table(32, q), split._table(8, q)
    # Changing the current class complements the number of high-risk trials.
    likelihood = np.column_stack(
        [
            np.einsum(
                "ijk,ia,jb,kc->abc", prior, long, short, short, optimize=True
            ).ravel()
            for prior in (mass, mass[::-1, ::-1, ::-1])
        ]
    )
    np.testing.assert_allclose(likelihood.sum(0), 1, rtol=0, atol=1e-12)
    return likelihood


def posterior(grid, q):
    """Return P(current high | counts) with equal prior mass on each class."""
    grid, q = np.asarray(grid), np.asarray(q, dtype=np.float64)
    if grid.dtype.kind not in "iu" or not np.array_equal(
        grid, np.indices(SHAPE).reshape(3, -1).T
    ):
        raise ValueError(
            "Expected the complete 32, 8, 8 count grid in lexicographic order"
        )
    if q.shape != (2,) or not ((0 < q) & (q < 1)).all():
        raise ValueError("Expected two interior mismatch rates")
    likelihood = _conditional(_prior(), q)
    total = likelihood.sum(1)
    if not (total > 0).all():
        raise ArithmeticError("Unresolved count likelihood")
    return likelihood[:, 1] / total
