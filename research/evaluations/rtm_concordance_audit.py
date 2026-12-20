"""Independent NumPy replay of R5923/24 derivatives and both role traces."""

import numpy as np
import rtm_retrieval_audit as retrieval


def _array(a, shape, dtype=None):
    a = np.asarray(a)
    if (
        a.shape != shape
        or (a.dtype != dtype if dtype is not None else a.dtype.kind != "f")
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"Invalid finite array, expected {shape}")
    return a


def _compare(label, actual, expected):
    if not np.allclose(actual, expected, atol=1e-8, rtol=1e-9):
        raise ValueError(f"Incorrect {label}")
    return float(np.max(np.abs(actual - expected)))


def _training(x, v, d, errors):
    practice, mask = x["practice"], x["gradientMask"]
    if (
        practice.shape != (128,)
        or mask.shape != (128,)
        or mask.dtype != bool
        or mask.sum() != 64
        or len(set(practice) | set(x["direct"])) != 352
    ):
        raise ValueError("Training and evaluation displays must be disjoint")
    lengths = _array(v["gradLengths"], (64,), np.int64)
    if (lengths <= 0).any():
        raise ValueError("Empty gradient display")
    tokens = _array(v["gradTokens"], (int(lengths.sum()),), np.int64)
    if (tokens < 0).any():
        raise ValueError("Negative gradient token")
    _array(v["gradLogits"], (64, 2), np.float32)
    g = _array(v["grad"], (64, d), np.float32).astype(float)
    norms = np.sqrt(np.einsum("ij,ij->i", g, g))
    if (norms <= 0).any():
        raise ValueError("Undefined gradient direction")
    total = np.sum(g / norms[:, None], axis=0)
    norm = np.linalg.norm(total)
    if not norm > 0:
        raise ValueError("Vanishing mean direction")
    expected = (total / norm).astype(np.float32).astype(float)
    direction = _array(v["direction"], (d,), np.float32).astype(float)
    errors["direction"] = _compare("direction", direction, expected)
    # The projection uses the archived precision of the estimated direction.
    projected = np.sort(np.sum(g * expected, axis=1))
    k = (projected[31] + projected[32]) / 2
    sensitivity = _array(v["sensitivity"], (), np.float64)
    if k <= 0 or sensitivity <= 0:
        raise ValueError("Nonpositive median projection")
    errors["sensitivity"] = _compare("sensitivity", sensitivity, k)
    return k


def _read(name, x, v, d, errors):
    retrieval._addresses(x, v)
    keys = _array(v["keys"], (56, d))
    a, b = v["links"].T
    if (np.linalg.norm(keys.astype(float), axis=1) == 0).any() or np.any(
        np.all(keys[a] == keys[b], axis=1)
    ):
        raise ValueError("Ambiguous or empty episode keys")
    theta = _array(x[name + "theta"], (3,))
    heading = x[name + "heading"]
    adapted = {
        name + "Header": heading,
        name + "Theta": np.broadcast_to(theta, (224, 3)),
    }
    errors["signal"] = retrieval._signals(name, adapted, v)
    # Recover the signal again directly from the token margins, so replacing
    # both saved copies of the same field cannot influence the role replay.
    segments = np.split(v["margins"], np.cumsum(v["lengths"])[:-1])
    features = []
    for arr, active in zip(segments, v["counts"][:, 0], strict=True):
        gap = np.arctanh(arr[:active].astype(float).clip(-0.999999, 0.999999))
        n = len(heading)
        features.append((gap[n:].mean(), gap[:n].mean(), gap[-1]))
    return np.asarray(features) @ theta


def verify(name, x, v, m):
    """Validate the frozen display catalog, derivative summary and signed writes."""
    blocks = {"qwen": 12, "gemma": 17}
    if (
        name not in blocks
        or m["name"] != name
        or m["blockIndex"] != blocks[name]
        or m["scale"] != 0.05
        or m["ordinary"] != [6, 0]
        or m["restored"] != 0
    ):
        raise ValueError("Unregistered block or failed frozen-model checks")
    contrast = np.asarray(x[name + "contrast"])
    if contrast.ndim != 1 or not contrast.size:
        raise ValueError("Missing training direction")
    d = len(contrast)
    _array(contrast, (d,))
    errors = {"contrastNorm": _compare("contrast norm", np.linalg.norm(contrast), 1)}
    k = _training(x, v, d, errors)
    z = _read(name, x, v, d, errors)
    h = _array(v["lastH"], (224, d), np.float32).astype(float)
    norm = np.linalg.norm(h, axis=1)
    mean, sd, scale = _array(x[name + "normal"], (3,))
    size = _array(x[name + "size"], (4,))
    residual = _array(x[name + "residual"], (4,))
    intercept, slope = _array(x[name + "proxy"], (2,))
    if (norm <= 0).any() or sd <= 0 or scale <= 0 or (size <= 0).any():
        raise ValueError("Invalid normalization scale")
    cosine = np.sum(h * contrast, axis=1) / norm
    c = np.clip((cosine - mean) / sd, -3, 3)
    t = np.tanh(z)
    w = residual / size
    fit = t * (w[0] + w[1] * abs(t) + w[2] * abs(c) + w[3] * c**2)
    u = scale * np.clip(fit, -1, 1)
    proxy = intercept + slope * c
    trace = _array(v["roleTrace"], (224, 2, 7), np.float64)
    for j, sign in enumerate((1, -1)):
        request = u if j == 0 else -u - 2 * proxy
        step = np.sign(request) * np.minimum(abs(request) / k, norm / 20)
        columns = {
            "signal": sign * z,
            "cosine": cosine,
            "standardized": c,
            "residual": sign * u,
            "proxy": proxy,
            "request": request,
            "step": step,
        }
        for i, (label, expected) in enumerate(columns.items()):
            err = _compare(label, trace[:, j, i], expected)
            errors[label] = max(errors.get(label, 0.0), err)
    return errors
