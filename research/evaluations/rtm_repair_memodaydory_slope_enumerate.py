"""Exact integer replay of single-situation corrections and withdrawals."""

from itertools import product

import numpy as np


def brute(x):
    """Return current totals, per-situation worst dots and safety after checking j.

    Each of the four vectors already groups all translations of a single
    label. A correction can keep or reverse each vector, or delete all four.
    """
    if (
        type(x) is not np.ndarray
        or x.dtype != np.int64
        or x.ndim != 4
        or not len(x)
        or x.shape[1:3] != (8, 4)
        or not 1 <= x.shape[3] <= 64
        or (x < -10000).any()
        or (x > 10000).any()
    ):
        raise ValueError("Expected bounded int64 contributions [N,8,4,D], 1 <= D <= 64")
    # Each total coordinate has magnitude <= 32 * 10000, so even a dot
    # product at maximum width has magnitude <= 64 * 320000^2 < 2^63.
    edits = np.array([*product((-1, 1), repeat=4), (0, 0, 0, 0)], dtype=np.int64)
    total = x.sum(axis=(1, 2))
    lower = np.empty((len(x), 8), dtype=np.int64)
    for j in range(8):
        group = x[:, j]
        retained = total - group.sum(axis=1)
        corrected = edits @ group
        corrected += retained[:, None, :]
        dots = np.einsum("nd,nkd->nk", total, corrected)
        lower[:, j] = dots.min(axis=1)

    safe_after = np.empty_like(lower, dtype=bool)
    for j in range(8):
        # Verification ruled out changes to j only. A zero dot is not safe.
        others = np.arange(8) != j
        safe_after[:, j] = (lower[:, others] > 0).all(axis=1)
    return total, lower, safe_after
