"""R7173. Reconstruct local query projections from distances to visible examples."""

import numpy as np

_EPS = 1e-12
_STATES = np.array(((1, 1), (-1, -1), (-1, 1), (1, -1)))


def _pairs(order, variants, labels):
    if (
        order.shape != (128, 4)
        or order.dtype.kind not in "iu"
        or not np.isin(order, np.arange(64)).all()
        or variants.shape != (64,)
        or variants.dtype.kind not in "iu"
        or not np.isin(variants, (0, 1)).all()
    ):
        raise ValueError("Invalid history indices")
    ordered = np.sort(order, axis=1)
    if not np.array_equal(ordered, 4 * (ordered[:, :1] // 4) + np.arange(4)):
        raise ValueError("Expected a permutation of one history block")
    variant = variants[order]
    if (variant.sum(axis=1) != 2).any():
        raise ValueError("Expected two examples from each input")
    if (
        labels.shape != (4, 128, 2, 4)
        or labels.dtype.kind not in "fiu"
        or not np.isin(labels, (-1, 1)).all()
        or not np.array_equal(labels[:, :, 1], -labels[:, :, 0])
        or not np.array_equal(labels[:, :, 0], labels[0, :, 0] * _STATES[:, variant])
    ):
        raise ValueError("Invalid signed states or displayed label order")

    # Pair the two rows for each input by their displayed position.
    pairs = np.argsort(variant, axis=1, kind="stable").reshape(128, 2, 2)
    first, second = pairs[:, :, 0], pairs[:, :, 1]
    signs = np.take_along_axis(labels, first[None, :, None], axis=-1)
    opposite = np.take_along_axis(labels, second[None, :, None], axis=-1)
    if not np.array_equal(signs, -opposite):
        raise ValueError("Each input requires one label of each sign")
    return first, second, signs


def reconstruct(hidden, order, variants, labels, u):
    """Return per-input projections, their agreed mean, and its gated value."""
    hidden, order, variants, labels, u = map(
        np.asarray, (hidden, order, variants, labels, u)
    )
    if (
        hidden.ndim != 4
        or hidden.shape[:3] != (128, 2, 5)
        or hidden.shape[-1] == 0
        or hidden.dtype != np.float32
        or not np.isfinite(hidden).all()
        or u.shape != (4, 128)
        or u.dtype.kind not in "fiu"
        or not np.isfinite(u).all()
        or (np.abs(u.astype(float)) > 1).any()
    ):
        raise ValueError("Invalid neutral marker states or relation score")
    first, second, signs = _pairs(order, variants, labels)
    x = hidden.astype(np.float64)
    lengths = np.linalg.norm(x, axis=-1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("Cannot normalize a zero marker")
    x /= lengths
    query = x[:, :, 4:5]
    a = np.take_along_axis(x, first[:, None, :, None], axis=2)
    b = np.take_along_axis(x, second[:, None, :, None], axis=2)
    # The difference in squared distances to the endpoints, divided by
    # their squared separation, is the projected coordinate. Factor the
    # difference before summing to retain precision near equal distances.
    gap = np.sum((a - b) * ((query - b) + (query - a)), axis=-1)
    separation = np.sum((a - b) ** 2, axis=-1)
    ratio = np.divide(
        gap, separation, out=np.zeros_like(gap), where=separation > 4 * _EPS
    )
    part = signs * np.clip(ratio, -1, 1)
    same = (part.min(axis=-1) > _EPS) | (part.max(axis=-1) < -_EPS)
    agree = np.where(same, part.mean(axis=-1), 0.0)
    gated = agree * (1.0 - np.abs(u.astype(float))[:, :, None])
    return part, agree, gated
