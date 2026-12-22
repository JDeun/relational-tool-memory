"""R8287. Fit independent ridge and cosine gates using only pre-write training rows."""

import numpy as np
from rtm_repair_memowritescope_gate import _unit


def fit(train, labels, test, general):
    """Return scores and decisions in test-then-general order."""
    train, labels, test, general = map(np.asarray, (train, labels, test, general))
    for matrix, n in ((train, 256), (test, 256), (general, 120)):
        if (
            matrix.ndim != 2
            or matrix.shape[0] != n
            or not matrix.shape[1]
            or matrix.shape[1] != train.shape[1]
            or matrix.dtype.kind != "f"
        ):
            raise ValueError("Expected floating pre-write rows of consistent width")
    if (
        labels.shape != (256,)
        or labels.dtype.kind not in "iu"
        or not np.array_equal(np.sort(labels), np.repeat([0, 1], 128))
    ):
        raise ValueError("Expected exactly 128 enabled and 128 disabled labels")

    x = _unit(train)
    mean = x.mean(axis=0)
    centered = x - mean
    gram = centered @ centered.T
    weights = np.linalg.solve(gram + 0.01 * np.eye(len(x)), 2.0 * labels - 1.0)
    direction = centered.T @ weights

    enabled = x[labels == 1]
    center = _unit(enabled.mean(axis=0, keepdims=True))[0]
    threshold = np.asarray((enabled @ center).min())

    queries = np.vstack((_unit(test), _unit(general)))
    ridge = (queries - mean) @ direction
    cosine = queries @ center
    return {
        "scores": np.column_stack((ridge, cosine - threshold)),
        "allow": np.column_stack((ridge > 0.0, cosine >= threshold)),
        "threshold": threshold,
        "direction": direction,
    }
