"""Local loss descent for both possible labels of each paired slope contribution."""

import numpy as np


def _validate(inputs, params):
    if (
        not isinstance(inputs, (tuple, list))
        or len(inputs) != 6
        or not isinstance(params, dict)
        or set(params) != {"vector", "mean", "direct"}
    ):
        raise ValueError("Expected six input arrays and three fitted parameters")
    h, gradient, margin, a, scenario, bit = inputs
    if type(h) is not np.ndarray or h.ndim != 2 or not h.shape[1]:
        raise ValueError("Expected a hidden-state matrix")
    d = h.shape[1]
    for name, x, shape, dtype in (
        ("h", h, (64, d), np.float32),
        ("gradient", gradient, (64, d), np.float32),
        ("margin", margin, (64,), np.float32),
        ("a", a, (64,), np.float64),
        ("scenario", scenario, (64,), np.int64),
        ("bit", bit, (64,), np.int64),
        ("vector", params["vector"], (d,), np.float32),
        ("mean", params["mean"], (), np.float32),
        ("direct", params["direct"], (d,), np.float32),
    ):
        if (
            type(x) is not np.ndarray
            or x.dtype != dtype
            or x.shape != shape
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid {name} array")
    if (
        (scenario < 0).any()
        or (scenario > 7).any()
        or (bit < 0).any()
        or (bit > 3).any()
        or (np.bincount(4 * scenario + bit, minlength=32) != 2).any()
    ):
        raise ValueError("Expected exactly two rows for each scenario and bit")


def gains(inputs, params):
    """Return negative loss derivatives in FP64, summed over both translations.

    Axes are scenario, bit (2*question+source), possible label (0, 1) and
    method (write, average, proxy). Both labels use the same frozen coefficients.
    """
    _validate(inputs, params)
    h, gradient, margin, a, scenario, bit = inputs
    hidden = h.astype(np.float64)
    unit = hidden / np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-12)
    slopes = np.column_stack(
        (
            gradient.astype(np.float64) @ params["vector"].astype(np.float64),
            np.full(64, float(params["mean"]), dtype=np.float64),
            unit @ params["direct"].astype(np.float64),
        )
    )
    # Evaluate both residuals as signed sigmoid tails. Computing 1 - sigmoid(m)
    # would discard the small positive derivative for large positive margins.
    sign = np.array([-1.0, 1.0])
    result = np.zeros((8, 4, 2, 3), dtype=np.float64)
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        residual = sign * np.exp(-np.logaddexp(0.0, margin[:, None] * sign))
        rows = (residual * a[:, None])[..., None] * slopes[:, None, :]
        np.add.at(result, (scenario, bit), rows)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite paired derivative")
    return result
