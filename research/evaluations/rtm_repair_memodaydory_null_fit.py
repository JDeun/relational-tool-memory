"""Label-independent, leave-one-scenario-out ridge operators for paired states."""

import numpy as np


def _operator(rows, per_scenario):
    """Map labels to out-of-fold scores with an economy SVD and penalty one."""
    result = np.zeros((len(rows), len(rows)), dtype=np.float64)
    index = np.arange(len(rows))
    for scenario in range(8):
        held = index // per_scenario == scenario
        train, test = index[~held], index[held]
        left, singular, right = np.linalg.svd(rows[train], full_matrices=False)
        shrinkage = singular / (1.0 + singular**2)
        result[np.ix_(test, train)] = ((rows[test] @ right.T) * shrinkage) @ left.T
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite SVD operator")
    return result


def operators(h, layout):
    """Return FP64 answer [64,64] and equality [32,32] operators in slot order.

    The input is in physical batch order. Each layout entry specifies the
    original slot of an adjacent pair. Both axes of the output are in original
    order, with all entries for a row's own scenario exactly zero.
    """
    if (
        not isinstance(h, np.ndarray)
        or h.ndim != 3
        or h.shape[:2] != (8, 8)
        or h.shape[2] < 1
        or h.dtype not in (np.float32, np.float64)
        or not np.isfinite(h).all()
    ):
        raise ValueError("Expected finite floating point states [8,8,width]")
    if (
        not isinstance(layout, np.ndarray)
        or layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError("Expected each of the 32 original slots exactly once")

    # Scatter physical pairs into scenario order before any train/test split.
    width = h.shape[2]
    pairs = np.empty((32, 2, width), dtype=np.float64)
    pairs[layout.ravel()] = h.reshape(32, 2, width)
    rows = pairs.reshape(64, width)
    # Scale first to preserve finite large and small states. A zero row stays zero.
    scale = np.max(np.abs(rows), axis=1, keepdims=True)
    np.divide(rows, scale, where=scale > 0, out=rows)
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    np.divide(rows, lengths, where=lengths > 0, out=rows)
    first, second = pairs[:, 0], pairs[:, 1]
    relation = np.column_stack((np.abs(first - second), first * second))
    return _operator(rows, 8), _operator(relation, 4)
