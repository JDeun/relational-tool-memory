"""Independent forward replay for the R6193–99 online direction comparison."""

import numpy as np


def paths(kernel, reward, schedule, start):
    """Return pre-request state masses, expected error/purchase rates and final masses."""
    kernel, reward, schedule = map(np.asarray, (kernel, reward, schedule))
    if (
        kernel.ndim != 4
        or kernel.shape[0] != 2
        or kernel.shape[2] != kernel.shape[3]
        or not all(kernel.shape)
        or reward.shape != (*kernel.shape[:3], 2)
        or kernel.dtype.kind not in "fiub"
        or reward.dtype.kind not in "fiub"
    ):
        raise ValueError(
            "Expected two orientations with matched transitions and rewards"
        )
    _, arms, states, _ = kernel.shape
    if (
        schedule.ndim != 2
        or not all(schedule.shape)
        or schedule.dtype.kind not in "iub"
        or not ((schedule == 0) | (schedule == 1)).all()
        or not isinstance(start, (int, np.integer))
        or isinstance(start, (bool, np.bool_))
        or not 0 <= start < states
    ):
        raise ValueError("Invalid direction schedules or starting state")

    kernel = kernel.astype(np.float64, copy=False)
    reward = reward.astype(np.float64, copy=False)
    for rates in (kernel, reward):
        if not ((rates >= 0) & (rates <= 1 + 1e-12)).all():
            raise ValueError("Probabilities must be finite and in the unit interval")
    if not np.allclose(kernel.sum(axis=-1), 1, rtol=0, atol=1e-12):
        raise ValueError("Transition rows must conserve probability")

    before = np.empty((*schedule.shape, arms, states))
    values = np.empty((*schedule.shape, arms, 2))
    after = np.empty((len(schedule), arms, states))
    for s, directions in enumerate(schedule):
        state = np.zeros((arms, 1, states))
        state[:, 0, start] = 1
        for t, direction in enumerate(directions):
            world = int(direction)
            before[s, t] = state[:, 0]
            values[s, t] = (state @ reward[world])[:, 0]
            state = state @ kernel[world]
        after[s] = state[:, 0]

    for distribution in (before, after):
        if not np.allclose(distribution.sum(axis=-1), 1, rtol=0, atol=1e-10):
            raise ValueError("Forward replay lost probability mass")
    return before, values, after
