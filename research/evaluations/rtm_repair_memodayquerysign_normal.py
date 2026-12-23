"""Independent primal checks of the six R9157 query-sign readers."""

import numpy as np


def _certify(heads, name, lang, states, target, mass):
    """Check a ridge optimum with an unpenalized intercept in raw sample units."""
    width = states.shape[1]
    params = []
    for field in ("loc", "sd", "w", "bias"):
        key = f"{name}_{field}"
        value = heads[key]
        shape = (2,) if field == "bias" else (2, width)
        if (
            value.shape != shape
            or value.dtype != np.float64
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid {key}")
        params.append(value[lang])
    loc, sd, w, bias = params
    center = states.mean(axis=0)
    centered = states - center
    scale = np.sqrt(np.mean(centered**2, axis=0))
    scale[scale < 1e-9] = 1.0
    if (
        np.any(sd <= 0)
        or not np.allclose(loc, center, rtol=1e-10, atol=1e-12)
        or not np.allclose(sd, scale, rtol=1e-10, atol=1e-12)
        or not np.isclose(bias, target.mean(), rtol=0, atol=1e-10)
    ):
        raise ValueError(f"Invalid {name} standardization or bias, language {lang}")

    # Test the primal gradient without solving the dual training system.
    # Each signed copy has half weight, so a report retains total mass one.
    z = centered / scale
    residual = z @ w + bias - target
    gradient = mass * (z.T @ residual) + (0.1 * width) * w
    reference = 1 + mass * np.max(np.abs(z.T @ target))
    if (
        not np.isfinite(gradient).all()
        or not np.isfinite(residual).all()
        or w @ w <= 1e-16
        or abs(residual.mean()) > 1e-8
        or np.max(np.abs(gradient)) > 1e-8 * reference
    ):
        raise ValueError(f"Failed {name} normal equations, language {lang}")


def check(bank, train, heads):
    """Certify both signed readers and four direct controls by language."""
    labels = bank["labels"]
    if (
        labels.shape != (64, 4)
        or labels.dtype.kind not in "biu"
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Expected 64 alternating language rows of four binary labels")
    keys = ("x", "a", "y", "minus")
    width = train["x"].shape[-1]
    for key in keys:
        state = train[key]
        if (
            not width
            or state.shape != (*labels.shape, width)
            or state.dtype.kind != "f"
            or not np.isfinite(state).all()
        ):
            raise ValueError(f"Invalid {key} training capture")

    for lang in (0, 1):
        target = 2.0 * labels[lang::2].ravel() - 1.0
        x, a, y, minus = (
            train[key][lang::2].reshape(-1, width).astype(float, copy=False)
            for key in keys
        )
        # The bypass moves only the attention contribution after the block.
        # Its negative branch never reads the measured query-flip output.
        signed = np.concatenate((target, -target))
        for name, negative in (("internal", minus), ("bypass", y - 2.0 * a)):
            paired = np.vstack((y, negative))
            _certify(heads, name, lang, paired, signed, mass=0.5)
        direct = (("x", x), ("a", a), ("y", y), ("joint", np.hstack((x, y))))
        for name, states in direct:
            _certify(heads, name, lang, states, target, mass=1.0)
