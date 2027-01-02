"""R8647. Independently reconstruct both policy components and their signed edits."""

import numpy as np


def _array(src, key, shape):
    value = np.asarray(src[key])
    if (
        value.shape != shape
        or value.dtype.kind not in "iuf"
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"Invalid {key}")
    return value.astype(np.float64, copy=False)


def _features(x, center):
    delta = x - center[:, None, :]
    norm = np.sqrt(np.sum(delta**2, axis=2, keepdims=True))
    unit = delta / np.where(norm == 0, 1, norm)
    return np.hstack((unit[0], unit[1])) / np.sqrt(2)


def _fit(x, target, *, odd=False, copies=1):
    """One row per independent training view, with the same full loss scale."""
    center = np.zeros_like(x[:, 0]) if odd else x.mean(axis=1)
    design = _features(x, center)
    mean = np.zeros(design.shape[1]) if odd else design.mean(axis=0)
    bias = 0.0 if odd else target.mean()
    h = design - mean
    eigen, vectors = np.linalg.eigh(h @ h.T)
    penalty = np.array([1.0, 0.01]) / copies
    spectrum = (vectors.T @ (target - bias))[:, None]
    coeff = vectors @ (spectrum / (eigen[:, None] + penalty))
    weights = h.T @ coeff
    return center, weights, bias - mean @ weights


def _error(x, y):
    return np.max(np.abs(x - y))


def audit(raw, ep, name):
    """Rebuild the fit from training states and source labels implied by row order."""
    shape = np.shape(raw["train"])
    if len(shape) != 3 or shape[:2] != (2, 256) or not shape[2]:
        raise ValueError("Expected two sets of 256 training states")
    width = shape[2]
    train = _array(raw, "train", shape)
    a, b = (_array(raw, k, (2, 512, width)) for k in ("left", "right"))
    # Canonical order cycles through (++), (+-), (-+), (--) at both destinations.
    labels = np.tile([1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0], 32)
    correct_labels = np.array_equal(labels, _array(ep, "label", (256,)))
    x, y = train[:, ::2], train[:, 1::2]
    first, second = labels[::2], labels[1::2]
    # The two destination rows for a policy are identical for the mean and
    # opposite for the odd component. Their squared losses are identical.
    fits = (
        _fit((x + y) / 2, (first + second) / 2, copies=2),
        _fit(x - y, (first - second) / 2, odd=True, copies=2),
        _fit(train, labels),
    )
    weight_error = max(
        _error(_array(raw, k, values.shape), values)
        for k, values in zip(
            ("centers", "weights", "offsets"),
            (np.stack(column) for column in zip(*fits, strict=True)),
            strict=True,
        )
    )
    scores = []
    for views, (center, weights, offset) in zip(
        ((a + b) / 2, a - b, a), fits, strict=True
    ):
        scores.append(_features(views, center) @ weights + offset)
    saved = [_array(raw, key, (512, 2)) for key in ("u", "v", "single")]
    score_error = max(_error(v, w) for v, w in zip(scores, saved, strict=True))
    z = scores[0][:, 0] + scores[1][:, 0]
    actual = saved[0][:, 0] + saved[1][:, 0]
    flips = np.count_nonzero((z >= 0) != (actual >= 0))

    rank = _array(ep, name + "_learned", (3, 2, 2, width))
    signs = _array(ep, name + "_orientation", (3,))
    if not np.all(np.abs(signs) == 1):
        raise ValueError("Invalid frozen orientation")
    direction = rank[:, 0, 1] * signs[:, None]
    gate = np.tanh(3 * z)
    observed = _array(raw, "delta", (3, 2, 512, width))
    edit_error = 0.0
    for view, (state, scale) in enumerate(((a[0], gate), (b[0], -gate))):
        rms = np.sqrt(np.maximum(np.mean(state**2, axis=1), 1e-12))
        for seed, vector in enumerate(direction):
            edit = np.outer(scale * rms, vector)
            edit_error = max(edit_error, _error(observed[seed, view], edit))
    valid = (
        correct_labels
        and weight_error < 1e-8
        and score_error < 1e-8
        and edit_error < 0.003
        and flips == 0
    )
    return {
        "mathValid": np.asarray(valid),
        "weightError": np.asarray(weight_error),
        "scoreError": np.asarray(score_error),
        "editError": np.asarray(edit_error),
        "directFlip": np.asarray(flips),
    }
