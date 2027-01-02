"""Independent one-step decoder check from a finite support and uniform noise."""

import numpy as np


def _independent():
    # Entries are P(observation, left, right), not a posterior given the probe.
    # Testing one of the targets determines it. The other target remains free.
    joint = np.full((4, 16, 16, 16), 1 / 4096, dtype=np.float64)
    joint[0] = np.eye(16)[:, :, None] / 256
    joint[1] = np.eye(16)[:, None, :] / 256
    return joint.reshape(4, 16, 256)


_UNIFORM = _independent()


def audit(h, prior):
    """Return unrounded probe values, selected endpoint and 4 by 16 pair IDs."""
    history = np.asarray(h)
    p = np.asarray(prior, dtype=np.float64)
    if (
        history.shape != (4, 4)
        or history.dtype.kind not in "iu"
        or np.any((history < 0) | (history > 15))
    ):
        raise ValueError("expected four snapshots of four 4-bit configurations")
    if (
        p.shape != (8,)
        or not np.all(np.isfinite(p))
        or np.any(p < 0)
        or abs(p.sum() - 1) > 1e-6
    ):
        raise ValueError("invalid component probabilities")

    recent, second, third, oldest = history[::-1].tolist()
    mass = _UNIFORM * p[7]

    def add(world, weight):
        pair = world[0] * 16 + world[1]
        for endpoint, obs in enumerate(world):
            mass[endpoint, obs, pair] += weight

    for row, weight in zip((recent, second, third, oldest), p[:4], strict=True):
        add(row, weight)
    for row, weight in zip((second, third, oldest), p[4:7], strict=True):
        if weight == 0:
            continue
        for mask in range(16):
            # Flip only the bits in which the selected earlier snapshot differs.
            # A single mask applies to all services, including the probe.
            world = [
                new ^ ((new ^ old) & mask) for new, old in zip(recent, row, strict=True)
            ]
            add(world, weight / 16)

    utilities = mass.max(axis=2).sum(axis=1)
    best = int(np.argmax(np.round(utilities, 12)))
    decoding = np.argmax(np.round(mass, 12), axis=2)
    return utilities, best, decoding


def delays(hits):
    """Distance to the next joint hit within three observations, with right censoring."""
    x = np.asarray(hits)
    if x.ndim != 2 or not np.isin(x, (0, 1)).all():
        raise ValueError("expected a binary sequence matrix")
    result = np.full(x.shape, -1, dtype=np.int64)
    if x.shape[1] >= 3:
        windows = np.lib.stride_tricks.sliding_window_view(x, 3, axis=1)
        result[:, :-2] = np.where(windows.any(axis=2), windows.argmax(axis=2), 3)
    return result
