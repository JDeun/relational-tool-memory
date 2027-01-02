"""Independent replay of tool-local and shared state in request order."""

import numpy as np


def trace(kernel, world, spend, local):
    """Return the distribution just before each request and all terminal states."""
    kernel, world, spend = map(np.asarray, (kernel, world, spend))
    if (
        kernel.ndim != 5
        or kernel.shape[:3] != (3, 2, 2)
        or kernel.shape[-2] != kernel.shape[-1]
        or kernel.shape[-1] % 2 != 1
        or kernel.dtype.kind not in "fiub"
    ):
        raise ValueError("Expected square transition matrices with an odd state count")
    if (
        world.ndim != 3
        or not len(world)
        or world.shape[1:] != (64, 3)
        or spend.shape != world.shape
        or not isinstance(local, (bool, np.bool_))
    ):
        raise ValueError("Invalid scenario shapes or state-sharing flag")
    for data in (world, spend):
        if data.dtype.kind not in "iub" or not ((data == 0) | (data == 1)).all():
            raise ValueError("Directions and inspection flags must be binary")

    kernel = kernel.astype(np.float64, copy=False)
    if not ((kernel >= 0) & (kernel <= 1 + 1e-12)).all() or not np.allclose(
        kernel.sum(axis=-1), 1, rtol=0, atol=1e-12
    ):
        raise ValueError("Invalid transition probabilities")

    states = kernel.shape[-1]
    before = np.empty((*world.shape, states))
    after = np.zeros((len(world), 3 if local else 1, states))
    after[:, :, states // 2] = 1
    for s in range(len(world)):
        for t in range(64):
            for tool in range(3):
                slot = tool if local else 0
                before[s, t, tool] = after[s, slot]
                step = kernel[tool, int(world[s, t, tool]), int(spend[s, t, tool])]
                after[s, slot] = before[s, t, tool] @ step

    for population in (before, after):
        if not np.allclose(population.sum(axis=-1), 1, rtol=0, atol=1e-10):
            raise ValueError("Probability mass lost during tool replay")
    return before, after
