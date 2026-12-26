"""Reconstruct R6124 projections by comparing squared distances to past records."""

import numpy as np


def _compare(centers):
    first, second = centers[:, :1], centers[:, 1:2]
    current = centers[:, 2:]
    span = np.square(first - second).sum(axis=-1)
    advantage = (np.square(current - second) - np.square(current - first)).sum(axis=-1)
    score = np.divide(advantage, span, out=np.zeros_like(advantage), where=span > 1e-12)
    return np.clip(score, -1.0, 1.0)


def reconstruct(points):
    """Return first-record proximity globally and by coordinate modulo eight."""
    points = np.asarray(points)
    if (
        points.ndim != 4
        or points.shape[1:3] != (6, 2)
        or not points.shape[-1]
        or points.dtype.kind != "f"
    ):
        raise ValueError("Expected floating-point records of shape (n, 6, 2, d)")
    points = points.astype(np.float64, copy=False)
    if not np.isfinite(points).all():
        raise ValueError("Record coordinates must be finite")
    centers = points.mean(axis=2)
    grouped = np.stack([_compare(centers[..., j::8]) for j in range(8)], axis=-1)
    return _compare(centers), grouped
