"""R9590. Reconstruct the two detectors with primal ridge and folded inference."""

import numpy as np

NAMES = ("contrast", "plain")


def _features(actual, neutral, panels):
    width = actual.shape[-1]
    shape = (*panels, 2, 64, 4, width)
    for states in (actual, neutral):
        if (
            not width
            or states.shape != shape
            or states.dtype != np.float32
            or not np.isfinite(states).all()
        ):
            raise ValueError("Invalid paired detector inputs")
    # Promote before differencing to avoid subtracting two rounded FP32 deltas.
    left, right = np.moveaxis(actual, -4, 0)
    base_left, base_right = np.moveaxis(neutral, -4, 0)
    delta = np.subtract(left, right, dtype=np.float64)
    base = np.subtract(base_left, base_right, dtype=np.float64)
    return np.abs(delta - base), np.abs(delta)


def _fields(params, name, width):
    fields = []
    for part in ("loc", "sd", "w", "bias"):
        value = params[name + "_" + part]
        shape = (2,) if part == "bias" else (2, width)
        if (
            value.shape != shape
            or value.dtype != np.float64
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Malformed {name} {part}")
        fields.append(value)
    if (fields[1] <= 0).any():
        raise ValueError("Expected positive scales")
    return fields


def _primal(rows, target):
    width = rows.shape[-1]
    matrix = rows.reshape(-1, width)
    center = matrix.mean(axis=0)
    centered = matrix - center
    scale = np.sqrt(np.mean(centered**2, axis=0))
    scale[scale < 1e-9] = 1
    z = centered / scale
    # Solve in feature space. The fitted implementation solves in sample space.
    y = target.ravel().astype(float)
    bias = y.mean()
    system = z.T @ z
    system.flat[:: width + 1] += width / 10
    weights = np.linalg.solve(system, z.T @ (y - bias))
    return center, scale, weights, bias


def _error(supplied, expected):
    np.testing.assert_allclose(supplied, expected, rtol=0, atol=1e-8, equal_nan=False)
    return np.max(np.abs(supplied - expected))


def check(model, actual, neutral, labels, params, oof):
    """Check each training parameter and every leave-one-panel-out prediction."""
    if (
        model not in (0, 1)
        or labels.shape != (5, 64, 4)
        or not np.isin(labels, (-1, 1)).all()
    ):
        raise ValueError("Unexpected backbone or signed targets")
    if oof.shape != (2, 5, 64, 4) or not np.isfinite(oof).all():
        raise ValueError("Invalid held-out predictions")
    errors = np.zeros(2)
    for method, x in enumerate(_features(actual, neutral, (5,))):
        fields = _fields(params, NAMES[method], x.shape[-1])
        for lang in (0, 1):
            rows, y = x[:, lang::2], labels[:, lang::2]
            full = _primal(rows, y)
            for field, expected in zip(fields, full, strict=True):
                errors[method] = max(errors[method], _error(field[lang], expected))
            for hold in range(5):
                train = np.arange(5) != hold
                loc, sd, w, bias = _primal(rows[train], y[train])
                expected = ((rows[hold] - loc) / sd) @ w + bias
                err = _error(oof[method, hold, lang::2], expected)
                errors[method] = max(errors[method], err)
    return errors


def margins(actual, neutral, params):
    """Fold the normalization into the affine map in raw feature coordinates."""
    scores = np.empty((2, 64, 4))
    for method, x in enumerate(_features(actual, neutral, ())):
        loc, sd, w, bias = _fields(params, NAMES[method], x.shape[-1])
        slope = w / sd
        origin = bias - (loc * slope).sum(axis=1)
        for lang in (0, 1):
            scores[method, lang::2] = x[lang::2] @ slope[lang] + origin[lang]
    return scores.reshape(2, 16, 16)
