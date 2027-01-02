"""Exact alignment of integer training directions under one scenario edit."""

import numpy as np


def bounds(x):
    """Return each total and the least attainable dot product for each scenario.

    The comparison always uses the unmodified total as the first operand.
    Each of four contributions already combines both translations of a bit.
    """
    if (
        type(x) is not np.ndarray
        or x.dtype != np.int64
        or x.ndim != 4
        or not len(x)
        or x.shape[1:3] != (8, 4)
        or not 1 <= x.shape[3] <= 64
        or (x < -10_000).any()
        or (x > 10_000).any()
    ):
        # Check both limits directly. abs(INT64_MIN) would overflow.
        raise ValueError(
            "Expected nonempty int64[N,8,4,D], D=1..64, entries in [-10000,10000]"
        )

    # |total[d]| <= 320000, so its squared norm is at most 6.5536e12.
    # Twice the sum of four positive projections is at most 1.6384e12.
    total = x.sum(axis=(1, 2))
    norm2 = np.einsum("nd,nd->n", total, total)
    projection = np.einsum("nsbd,nd->nsb", x, total)
    # Flipping a bit subtracts twice its projection, independently of all
    # other flips. Deleting subtracts the signed sum of the four projections,
    # which never exceeds twice their positive sum. Thus the minimum is exact.
    lower = norm2[:, None] - 2 * np.maximum(projection, 0).sum(axis=2)
    return total, lower


def select(lower):
    """Return -1 for strict alignment under every edit, else the first worst index."""
    if (
        type(lower) is not np.ndarray
        or lower.dtype != np.int64
        or lower.ndim != 2
        or not len(lower)
        or lower.shape[1] != 8
    ):
        raise ValueError("Expected nonempty int64[N,8] lower bounds")
    return np.where((lower > 0).all(axis=1), -1, lower.argmin(axis=1)).astype(np.int64)
