"""Independent cosine-based reconstruction of the pre-write scope decision."""

import numpy as np


def _unit_vectors(rows, size, width):
    rows = np.asarray(rows)
    if (
        rows.ndim != 2
        or rows.shape[0] != size
        or not rows.shape[1]
        or (width is not None and rows.shape[1] != width)
        or rows.dtype.kind != "f"
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Expected finite floating-point hidden states")
    # Rescale first so that finite inputs with extreme magnitudes are safe.
    unit = rows.astype(np.float64, copy=True)
    maximum = np.max(np.abs(unit), axis=1, keepdims=True)
    if np.any(maximum == 0):
        raise ValueError("Hidden states must have nonzero length")
    unit /= maximum
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    return unit


def _center(vectors):
    center = vectors.mean(axis=0)
    length = np.linalg.norm(center)
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError("Training directions have a degenerate mean")
    return center / length


def replay(train, test, general, group):
    """Fit on training families only, then evaluate each held-out direction."""
    group = np.asarray(group)
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected 16 training families with eight sentences each")
    train = _unit_vectors(train, 1024, None)
    center = _center(train)
    membership = np.repeat(group, 8)
    loo = np.empty(1024, dtype=np.float64)
    for family in range(16):
        held = membership == family
        # Rebuild the center directly from the retained rows in this fold.
        loo[held] = train[held] @ _center(train[~held])
    threshold = np.asarray(loo.min())
    cosine = np.concatenate(
        (
            _unit_vectors(test, 1024, center.size) @ center,
            _unit_vectors(general, 120, center.size) @ center,
        )
    )
    return {
        "center": center,
        "loo": loo,
        "threshold": threshold,
        "cosine": cosine,
        "allow": cosine >= threshold - 1e-12,
    }
