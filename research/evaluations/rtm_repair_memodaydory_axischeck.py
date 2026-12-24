"""Construct the two-sign feasibility table by exhibiting integer witnesses."""

from itertools import product

import numpy as np


def witness():
    """Return dense positive ranks and feasible big-endian A/B bit patterns.

    For nonzero v divide both inequalities by abs(v). Each remaining offset
    x is compared strictly against integers in [-3, 3]. Replacing x by
    ceil(x) preserves every such comparison, including equality. Clipping
    the result to [-4, 4] preserves all signs as well. The constant signs
    at v=0 can also be produced with offsets of magnitude 4 and v=1.
    """
    triples = product(range(4), range(4), range(1, 4))
    ranks = np.array(
        [r for r in triples if len(set(r) - {0}) == max(r)], dtype=np.int64
    )
    table = np.zeros((1 << 12, len(ranks)), dtype=np.bool_)
    offsets = range(-4, 5)
    for col, (i, j, k) in enumerate(ranks.tolist()):
        times = (0, k, i, -i, j, -j)
        for u, w, v in product(offsets, offsets, (-1, 1)):
            pattern = 0
            for t in times:
                pattern = (pattern << 1) | (u + t * v > 0)
                pattern = (pattern << 1) | (w - t * v > 0)
            table[pattern, col] = True
    return ranks, table
