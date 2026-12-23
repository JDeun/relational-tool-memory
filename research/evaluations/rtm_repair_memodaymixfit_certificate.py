"""R9389. Check the nine-weight training objective in primal coordinates."""

import numpy as np
from rtm_repair_memodayfocuspair_panel import _labels


def _check(heads, name, lang, states, target):
    width = states.shape[-1]
    params = []
    for field in ("loc", "sd", "w", "bias"):
        key = f"{name}_{field}"
        a = heads[key]
        shape = (2,) if field == "bias" else (2, width)
        if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key}")
        params.append(a[lang])
    loc, sd, w, bias = params

    # Each report pair has nine equally weighted rows. Check the population
    # moments before using the published coefficients in their own coordinates.
    x = states.reshape(9 * 128, width)
    center = x.mean(axis=0)
    scale = np.sqrt(np.mean(np.square(x - center), axis=0))
    scale[scale < 1e-9] = 1.0
    if (
        not np.allclose(loc, center, rtol=1e-10, atol=1e-12)
        or not np.allclose(sd, scale, rtol=1e-10, atol=1e-12)
        or not np.isclose(bias, target.mean(), rtol=0, atol=1e-12)
        or (sd <= 0).any()
    ):
        raise ValueError(f"Invalid {name} moments for language {lang}")

    # Multiplying the normal equations by nine removes the 1/9 row mass.
    # The unpenalized intercept has its own stationarity condition.
    z = (x - loc) / sd
    residual = z @ w + bias - target
    gradient = z.T @ residual + (0.1 * width * 9) * w
    error = np.max(np.abs(np.append(gradient, residual.sum())))
    if not np.isfinite(error) or error > 1e-7:
        raise ValueError(f"Failed {name} normal equations for language {lang}: {error}")
    return float(error)


def certify(train, captured, heads, index):
    """Check both languages of one backbone and return the worst normal residual."""
    width = train["x"].shape[-1]
    for states, shape in (
        (train["x"], (2, 64, 4, width)),
        (train["z"], (2, 64, 4, width)),
        (captured, (2, 9, 64, 4, width)),
    ):
        if (
            not width
            or states.shape != shape
            or states.dtype != np.float32
            or not np.isfinite(states).all()
        ):
            raise ValueError("Expected finite FP32 training states")

    # Independently reconstruct paired facts from the seeded R9267 edge order.
    facts = 2.0 * _labels(index, 926701) - 1.0
    steps = np.arange(9, dtype=np.float64)
    weights = np.column_stack((steps, 8 - steps)) / 8
    errors = []
    for lang in (0, 1):
        target = (weights @ facts[lang::2].reshape(128, 2).T).ravel()
        for i, name in enumerate(("inside", "avgProduct")):
            states = captured[i, :, lang::2].astype(np.float64)
            errors.append(_check(heads, name, lang, states, target))
        for key, name in (("x", "avgX"), ("z", "avgZ")):
            ends = train[key][:, lang::2].astype(np.float64).reshape(2, -1)
            states = (weights @ ends).reshape(9, 128, width)
            errors.append(_check(heads, name, lang, states, target))
    return max(errors)
