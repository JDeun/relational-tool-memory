"""Independent tool-local propagation with one inspection per four requests."""

import numpy as np


def flow(kernel, worlds):
    """Return joint pre-request and terminal distributions of availability and state."""
    kernel, worlds = np.asarray(kernel), np.asarray(worlds)
    if (
        kernel.ndim != 7
        or kernel.shape[:4] != (3, 2, 4, 2)
        or kernel.shape[4] % 2 != 1
        or kernel.shape[5:] != (2, kernel.shape[4])
        or kernel.dtype.kind not in "fiub"
    ):
        raise ValueError(
            "Expected matching availability/state axes and odd state count"
        )
    if (
        worlds.ndim != 3
        or worlds.shape[1:] != (64, 3)
        or not len(worlds)
        or worlds.dtype.kind not in "iub"
        or not ((worlds == 0) | (worlds == 1)).all()
    ):
        raise ValueError("Expected 64 binary directions for each of three tools")
    k = kernel.shape[4]
    matrix = kernel.astype(np.float64, copy=False).reshape(3, 2, 4, 2 * k, 2 * k)
    if not ((matrix >= 0) & (matrix <= 1 + 1e-12)).all() or not np.allclose(
        matrix.sum(-1), 1, rtol=0, atol=1e-12
    ):
        raise ValueError("Invalid transition probabilities")
    if matrix[:, :, :3, :k, k:].any() or matrix[:, :, 3, :, :k].any():
        raise ValueError(
            "Inspection availability must reset only at each block boundary"
        )

    before = np.empty((*worlds.shape, 2, k))
    after = np.empty((len(worlds), 3, 2, k))
    for s, schedule in enumerate(worlds):
        for tool in range(3):
            state = np.zeros(2 * k)
            state[k + k // 2] = 1
            for t, direction in enumerate(schedule[:, tool]):
                before[s, t, tool] = state.reshape(2, k)
                state = state @ matrix[tool, int(direction), t % 4]
            after[s, tool] = state.reshape(2, k)

    for distribution in (before, after):
        if not np.allclose(distribution.sum(axis=(-2, -1)), 1, atol=1e-10, rtol=0):
            raise ValueError("Probability mass lost in propagation")
    return before, after
