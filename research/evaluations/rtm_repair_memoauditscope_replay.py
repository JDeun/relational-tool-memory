"""Reconstruct matched audit histories independently of the scoring policy."""

import numpy as np
from rtm_repair_memoauditroute_replay import replay as route


def replay(shift):
    """Rebuild one paired environment, keeping the draw order fixed in both."""
    if not isinstance(shift, (int, np.integer)) or shift not in (0, 1):
        raise ValueError("Expected environment 0 or 1")
    rng = np.random.default_rng(820001)
    state = np.empty((32, 32), dtype=np.int64)
    state[:, 0] = rng.integers(3, size=32)
    for path in state:
        for t, u in enumerate(rng.random(31), 1):
            offset = 2 if u < 0.05 else int(u < 0.10)
            path[t] = (path[t - 1] + offset) % 3

    inversion = np.empty_like(state, dtype=bool)
    inversion[:, 0] = rng.integers(2, size=32)
    for path in inversion:
        for t, u in enumerate(rng.random(31), 1):
            path[t] = path[t - 1] ^ (u < 0.0625)
    if not shift:
        inversion.fill(False)

    source = np.array((0.9, 0.5, 0.1))[state]
    target = source.copy()
    target[inversion] = 1 - source[inversion]
    draw = rng.random(state.shape)
    outside = draw < source
    inside = draw < target
    error = rng.random(8192) >= np.repeat(target.ravel(), 8)
    order = np.empty((64, 128), dtype=np.int64)
    for block in order:
        block[:] = rng.permutation(128)

    local = route(inside)[1]
    external = route(outside)[1]
    gate = np.stack(
        (local[..., 0], external[..., 0], local[..., 2], local[..., 1], local[..., 4]),
        axis=-1,
    )
    return {
        "state": state,
        "inversion": inversion,
        "outside": outside,
        "inside": inside,
        "error": error,
        "order": order.ravel(),
        "gate": gate,
    }
