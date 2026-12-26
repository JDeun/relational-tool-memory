"""Independent least-squares reference for R6293–6301 scope writes."""

import numpy as np


def _cap(write, limit):
    length = np.linalg.norm(write, axis=-1)
    factor = np.divide(limit, length, out=np.ones_like(length), where=length > 0)
    return write * np.minimum(1.0, factor)[..., None]


def shifts(hidden, anchors, family, train):
    """Return projected and unrestricted writes for the last 48 prompt pairs."""
    hidden = np.asarray(hidden, dtype=np.float64)
    anchors = np.asarray(anchors, dtype=np.float64)
    family, train = np.asarray(family), np.asarray(train)
    if hidden.ndim != 4 or hidden.shape[:3] != (96, 2, 2) or not hidden.shape[-1]:
        raise ValueError("invalid prompt representations")
    if anchors.shape != (12, 2, 2, 2, hidden.shape[-1]):
        raise ValueError("invalid anchor representations")
    if not np.isfinite(hidden).all() or not np.isfinite(anchors).all():
        raise ValueError("nonfinite representations")
    if (
        family.shape != (96,)
        or family.dtype.kind not in "iu"
        or not np.isin(family, range(12)).all()
    ):
        raise ValueError("invalid family indices")
    if train.shape != (48,) or not np.array_equal(np.unique(train), [0, 1]):
        raise ValueError("expected both topics in the 48 training labels")

    diff = hidden[:, 0] - hidden[:, 1]
    training = diff[:48]
    centered = diff[48:] - training.mean(axis=0)
    contrast = training[train == 0].mean(axis=0) - training[train == 1].mean(axis=0)
    projected = np.empty_like(centered)
    for i, f in enumerate(family[48:]):
        for order in range(2):
            past = anchors[f, :, 0, order] - anchors[f, :, 1, order]
            design = np.column_stack((past[0], past[1], contrast[order]))
            coeff = np.linalg.lstsq(design, centered[i, order], rcond=1e-7)[0]
            projected[i, order] = design @ coeff
    limit = 0.1 * np.linalg.norm(hidden[48:, 0], axis=-1)
    return _cap(2 * projected, limit), _cap(2 * centered, limit)
