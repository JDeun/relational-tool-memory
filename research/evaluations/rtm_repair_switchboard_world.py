"""Time-varying connections between two services with two settings each."""

import numpy as np

F, P, T = 6, 12, 96
NAMES = ("stable", "swap", "oneFlag", "independent", "alias")


def generate(seed):
    """Draw source and unrelated bits once, before choosing any interventions."""
    rng = np.random.default_rng(seed)
    source = rng.integers(2, size=(F, P, T, 4), dtype=np.int8)
    variant = rng.integers(4, size=(F, P, T), dtype=np.int8)
    onset = rng.integers(17, 25, size=(F, P))
    end = rng.integers(67, 75, size=(F, P))
    fresh = rng.integers(2, size=source.shape, dtype=np.int8)

    # Each row maps an output cell to a source cell, or 4 for an unrelated bit.
    routes = np.empty((len(NAMES), P, 4), dtype=np.int8)
    routes[0] = (0, 1, 2, 3)
    routes[1] = (2, 3, 0, 1)
    routes[2, ::2] = (2, 1, 0, 3)
    routes[2, 1::2] = (0, 3, 2, 1)
    routes[3] = 4
    routes[4, ::2] = (0, 1, 0, 1)
    routes[4, 1::2] = (2, 3, 2, 3)
    t = np.arange(T)
    active = (onset[..., None] <= t) & (t < end[..., None])
    route = np.where(active[..., None], routes[:, None, :, None, :], routes[0, 0])
    return {
        "source": source,
        "variant": variant,
        "onset": onset,
        "end": end,
        "route": route,
        "fresh": fresh,
    }


def apply(source, route, fresh):
    """Route source cells, retaining each unrelated output's own fixed draw."""
    arrays = tuple(np.asarray(x) for x in (source, route, fresh))
    if any(x.shape[-1:] != (4,) or x.dtype.kind not in "iu" for x in arrays):
        raise ValueError("Expected integer arrays with four cells on the last axis")
    source, route, fresh = np.broadcast_arrays(*arrays)
    if (route < 0).any() or (route > 4).any():
        raise ValueError("Source indices must be in 0..4")
    indices = np.minimum(route, 3).astype(np.intp, copy=False)
    return np.where(route == 4, fresh, np.take_along_axis(source, indices, axis=-1))
