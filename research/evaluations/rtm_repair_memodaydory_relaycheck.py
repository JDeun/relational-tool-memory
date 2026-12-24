"""Independent full-matrix audit of synthetic relay edits and rollback."""

from itertools import product
from math import cos, pi, sin, sqrt

import numpy as np

TOL = 1e-9


def _row(row):
    old_a, old_b, high, observed, ri, hi, steps, angle = map(int, row)
    r = (0.0, 0.5, 0.875)[ri]
    height = (hi + 1) / 80
    addresses = np.array([[1.0, 0.0], [r, sqrt(1 - r * r)]])
    a, b = addresses
    state = np.linalg.solve(addresses, [[old_a * height, 1], [old_b * height, 1]])
    query = addresses / np.sqrt((addresses**2).sum(1, keepdims=True) + 1e-6)
    read = query / sqrt(2)
    limit = 0.05 * sqrt(2) * np.linalg.norm(read[0] @ state)
    value = np.array([observed * min(0.05, limit), 0.0])
    protect = np.eye(2) - np.outer(b, b)
    direction = protect @ a
    direction /= np.linalg.norm(direction)
    mismatch = observed != old_a
    gated = bool(high and mismatch)
    guarded = np.outer(direction, value)
    raw = np.outer(a, value)
    # Track complete states for base, unconditional, raw, once and repeated.
    delta = np.stack(
        (
            np.zeros_like(state),
            mismatch * guarded,
            gated * raw,
            gated * guarded,
            gated * guarded,
        )
    )
    initial = np.linalg.norm(delta, axis=(1, 2))
    bound = min(limit, 0.05 * np.linalg.norm(state))
    excess = float(max(0, initial.max() - bound))
    states = state + delta
    theta = angle * pi / 8
    key = np.array([cos(theta), sin(theta)])
    key /= sqrt(key @ key + 1e-6)
    transition = 0.98 * (np.eye(2) - 0.5 * np.outer(key, key))
    for t in range(steps):
        states = transition @ states
        # Restore only the edited difference, leaving the evolving base intact.
        for arm in (1, 4):
            states[arm] = states[0] + protect @ (states[arm] - states[0])
        lengths = np.linalg.norm(states - states[0], axis=(1, 2))
        excess = max(excess, float((lengths - initial * 0.98 ** (t + 1)).max()))

    clean = np.linalg.matrix_power(transition, steps) @ state
    direct = clean + np.linalg.matrix_power(protect @ transition, steps) @ delta[4]
    scores = np.empty((7, 2))
    scores[:5] = (read @ states)[:, :, 0]
    scores[5] = (observed if gated else old_a, old_b)
    scores[6] = (read @ direct)[:, 0]
    return scores, (read @ clean)[:, 0], excess


def _check(rows, scores, restored):
    if (
        scores.shape != (7, len(rows), 2)
        or restored.shape != (len(rows), 2)
        or any(
            x.dtype != np.float64 or not np.isfinite(x).all()
            for x in (scores, restored)
        )
    ):
        raise ValueError("Expected finite paired relay reads")
    reference, clean, excess = zip(*map(_row, rows), strict=True)
    replay = np.stack(reference, axis=1)
    errors = {
        "maxScoreError": float(abs(replay - scores).max()),
        "maxRestoreError": float(abs(restored - np.stack(clean)).max()),
        "maxRollbackError": float(abs(restored - scores[0]).max()),
        "maxClosedError": float(abs(scores[6] - scores[4]).max()),
        "maxNeighborError": float(abs(scores[[1, 4, 6], :, 1] - scores[0, :, 1]).max()),
        "maxBoundExcess": float(max(excess)),
    }
    if max(errors.values()) > TOL:
        raise ValueError("Relay scores, protection, rollback or norm bound failed")
    return {"reproduced": True, **errors}


def verify(arrays):
    """Check all registered combinations before any judgment using outcome weights."""
    rows = arrays["rows"]
    if rows.shape != (3456, 8) or rows.dtype != np.int64:
        raise ValueError("Expected the complete relay layout")
    signs = (-1, 1)
    expected = product(
        signs, signs, (0, 1), signs, range(3), range(3), (0, 1, 4), range(8)
    )
    if any(tuple(row) != item for row, item in zip(rows, expected, strict=True)):
        raise ValueError("Relay layout does not match the registration")
    return _check(rows, arrays["scores"], arrays["restored"])
