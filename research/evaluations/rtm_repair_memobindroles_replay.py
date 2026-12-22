"""Independent SVD replay for the two instruction roles and the scope check."""

import numpy as np


def _unit(rows, shape):
    x = np.asarray(rows)
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError(f"Expected finite floating vectors of shape {shape}")
    x = x.astype(np.float64, copy=False)
    scale = np.abs(x).max(axis=-1, keepdims=True)
    if (scale == 0).any():
        raise ValueError("Cannot normalize a zero vector")
    scaled = x / scale
    return scaled / np.sqrt((scaled * scaled).sum(axis=-1, keepdims=True))


def replay(train, labels, test, general):
    """Recover the uncentered two-output ridge and the train-only scope threshold."""
    labels = np.asarray(labels)
    if (
        labels.shape != (512, 2)
        or labels.dtype.kind != "i"
        or not np.isin(labels, (-1, 1)).all()
    ):
        raise ValueError("Expected two signed integer labels per training example")
    query = np.asarray(train["Query"])
    if query.ndim != 2 or not query.shape[1]:
        raise ValueError("Expected a nonempty training query width")
    width = query.shape[1]

    def contrast(data):
        unit = _unit(data["Mean"], (512, 2, width))
        return unit[:, 0] - unit[:, 1]

    fit = contrast(train)
    held = contrast(test)
    training = _unit(query, (512, width))
    evaluation = _unit(test["Query"], (512, width))
    ordinary = _unit(general, (120, width))

    # For X = U diag(s) V.T, X.T (X X.T + lambda I)^-1 shrinks each
    # singular direction by s / (s^2 + lambda), including at rank deficiency.
    u, s, vt = np.linalg.svd(fit, full_matrices=False)
    directions = vt.T @ ((s / (s * s + 0.01))[:, None] * (u.T @ labels.astype(float)))
    scores = held @ directions
    center = _unit(training.mean(axis=0), (width,))
    threshold = np.asarray(1 - 2 * (1 - (training @ center).min()))
    cosine = np.vstack((evaluation, ordinary)) @ center
    allow = (scores[:, 0] * scores[:, 1] > 0) & (cosine[:512] >= threshold)
    return {
        "directions": directions,
        "scores": scores,
        "center": center,
        "threshold": threshold,
        "cosine": cosine,
        "allow": allow,
    }
