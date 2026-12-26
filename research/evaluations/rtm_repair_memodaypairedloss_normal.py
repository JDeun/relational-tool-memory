"""Independent primal checks for paired-sign readers in R9144."""

import numpy as np

_FIELDS = ("loc", "sd", "w", "bias")


def _params(heads, name, width, lang):
    row = []
    for field in _FIELDS:
        key = f"{name}_{field}"
        x = heads[key]
        shape = (2,) if field == "bias" else (2, width)
        if x.shape != shape or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key}")
        row.append(x[lang])
    if np.any(row[1] <= 0):
        raise ValueError(f"Invalid scale for {name}")
    return row


def _verify_pair(positive, negative, y, old, heads, name, lang):
    width = positive.shape[1]
    # Equal mass on the two signs. Their pooled variance is the variance
    # of the pair midpoints plus the mean squared half-difference.
    midpoint = (positive + negative) / 2
    half_difference = (positive - negative) / 2
    center = midpoint.mean(axis=0)
    centered = midpoint - center
    scale = np.sqrt((centered**2 + half_difference**2).mean(axis=0))
    scale[scale < 1e-9] = 1.0
    common = centered / scale
    contrast = half_difference / scale
    target = contrast.T @ y
    tolerance = 1e-8 * (1 + np.abs(target).max())
    norms = []
    for params, penalty in ((old, 1), (heads, 4)):
        loc, sd, w, bias = _params(params, name, width, lang)
        if (
            bias != 0
            or not np.allclose(loc, center, rtol=1e-10, atol=1e-12)
            or not np.allclose(sd, scale, rtol=1e-10, atol=1e-12)
        ):
            raise ValueError(f"Invalid paired standardization or intercept for {name}")
        # At penalty one this is the ordinary ridge gradient for (+y,-y)
        # with half weight per copy. Positive ridge makes the solution unique.
        shared = common @ w
        residual = (
            contrast.T @ (contrast @ w - y)
            + penalty * (common.T @ shared)
            + (0.1 * width) * w
        )
        if not np.isfinite(residual).all() or np.max(np.abs(residual)) > tolerance:
            raise ValueError(
                f"Failed {name} normal equations, language {lang}, weight {penalty}"
            )
        norms.append(np.linalg.norm(shared))
    # Adding the optimality inequalities at weights one and four cancels
    # the contrast and ridge terms, leaving ||M w4||² <= ||M w1||².
    if not np.isfinite(norms).all() or norms[1] > norms[0] + 1e-9 * (1 + norms[0]):
        raise ValueError(f"Increased common score norm for {name}, language {lang}")


def check(obs, train, old, heads):
    """Verify both languages, both signs and the unchanged comparison readers."""
    labels = obs["labels"]
    if (
        labels.ndim != 3
        or labels.shape[0] != 2
        or labels.shape[1] % 2
        or not labels.size
        or not np.isin(labels, [0, 1]).all()
    ):
        raise ValueError("Expected binary labels for paired languages in A and B")
    width = train["b16"].shape[-1]
    states = ("b16", "b17", "bminus")
    for key in states:
        x = train[key]
        if (
            not width
            or x.shape != (*labels.shape[1:], width)
            or x.dtype.kind != "f"
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid training states for {key}")
    if not set(old).issubset(heads):
        raise ValueError("Missing R9119 keys")
    for name in ("axis", "f16", "f17", "joint"):
        for field in _FIELDS:
            key = f"{name}_{field}"
            if old[key].dtype != heads[key].dtype or not np.array_equal(
                old[key], heads[key]
            ):
                raise ValueError(f"Changed frozen projection {key}")
    for lang in (0, 1):
        y = 2.0 * labels[1, lang::2].ravel() - 1.0
        b16, b17, minus = (
            train[key][lang::2].reshape(-1, width).astype(float, copy=False)
            for key in states
        )
        loc, sd, axis, bias = _params(old, "axis", width, lang)
        length2 = axis @ axis
        if not np.isfinite(length2) or length2 <= 0:
            raise ValueError("Invalid reflection axis")
        score = ((b16 - loc) / sd) @ axis + bias
        bypass = b17 - np.outer(2 * score / length2, sd * axis)
        _verify_pair(b17, minus, y, old, heads, "internal", lang)
        _verify_pair(b17, bypass, y, old, heads, "bypass", lang)
