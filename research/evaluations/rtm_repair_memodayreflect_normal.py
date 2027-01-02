"""Independently certify the reflection axis and five ridge readouts.

Check the primal normal equations directly, without solving the training
system. A positive ridge penalty and an unpenalized intercept with positive
sample mass make the stationary point unique, even for constant features.
"""

import numpy as np


def _certify(fit, name, lang, x, y, mass=1.0):
    """Every row has weight mass, including one half for each signed copy."""
    width = x.shape[1]
    params = []
    for key in ("loc", "sd", "w", "bias"):
        value = fit[f"{name}_{key}"]
        shape = (2,) if key == "bias" else (2, width)
        if (
            value.shape != shape
            or value.dtype != np.float64
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid {name} {key}")
        params.append(value[lang])
    loc, sd, w, bias = params
    center = x.mean(axis=0)
    scale = np.sqrt(np.mean((x - center) ** 2, axis=0))
    scale[scale < 1e-9] = 1.0
    if (
        np.any(sd <= 0)
        or not np.allclose(loc, center, rtol=1e-10, atol=1e-12)
        or not np.allclose(sd, scale, rtol=1e-10, atol=1e-12)
        or not np.isclose(bias, y.mean(), rtol=0, atol=1e-10)
    ):
        raise ValueError(
            f"Incorrect {name} standardization or intercept, language {lang}"
        )

    z = (x - loc) / sd
    error = z @ w + bias - y
    gradient = mass * (z.T @ error) + (0.1 * width) * w
    reference = 1 + mass * np.max(np.abs(z.T @ y))
    if (
        not np.isfinite(gradient).all()
        or abs(error.mean()) > 1e-8
        or np.max(np.abs(gradient)) > 1e-8 * reference
    ):
        raise ValueError(f"Failed {name} ridge stationarity, language {lang}")
    return loc, sd, w, bias


def check(obs, train, fit):
    """Verify A/B data with alternating English and Korean policy rows."""
    labels = obs["labels"]
    if (
        labels.ndim != 3
        or labels.shape[0] != 2
        or labels.shape[1] % 2
        or labels.size == 0
        or labels.dtype.kind not in "iu"
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Expected two sets of binary labels with paired languages")
    width = train["a16"].shape[-1]
    keys = ("a16", "a17", "b16", "b17", "bminus")
    for key in keys:
        state = train[key]
        if (
            not width
            or state.shape != (*labels.shape[1:], width)
            or state.dtype.kind != "f"
            or not np.isfinite(state).all()
        ):
            raise ValueError(f"Invalid {key} training states")

    for lang in (0, 1):
        ya, yb = 2.0 * labels[:, lang::2].reshape(2, -1) - 1.0
        a16, a17, b16, b17, minus = (
            train[k][lang::2].reshape(-1, width).astype(float, copy=False) for k in keys
        )
        loc, sd, w, bias = _certify(fit, "axis", lang, a16, ya)
        norm2 = w @ w
        if not np.isfinite(norm2) or norm2 <= 0:
            raise ValueError("Reflection requires a nonzero axis")
        # Lift the displacement back to raw coordinates before adding it to
        # the unmodified block-17 output. This bypass never uses bminus.
        f = ((b16 - loc) / sd) @ w + bias
        bypass = b17 - np.outer(2 * f / norm2, sd * w)
        signed = np.concatenate((yb, -yb))
        for name, negative in (("internal", minus), ("bypass", bypass)):
            _certify(fit, name, lang, np.vstack((b17, negative)), signed, mass=0.5)

        full = np.concatenate((ya, yb))
        first = np.vstack((a16, b16))
        last = np.vstack((a17, b17))
        _certify(fit, "f16", lang, first, full)
        _certify(fit, "f17", lang, last, full)
        _certify(fit, "joint", lang, np.hstack((first, last)), full)
