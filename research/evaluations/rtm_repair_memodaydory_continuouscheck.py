"""Label-free grid enclosure for the extrema of projected relation corrections."""

import numpy as np

INTERVALS = 8192
ROUNDING = 1e-9


def _validate(raw, group, prior, arrays):
    if (
        group.shape != (64,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
        or raw["pre"].ndim != 2
        or raw["pre"].shape[1] < 4
    ):
        raise ValueError("Expected eight complete groups and four writer directions")
    d = raw["pre"].shape[1]
    for name, shape in (
        ("x", (64, 2 * d + 1)),
        ("z", (64, 2 * d + 1)),
        ("base", (64,)),
        ("norm", (64,)),
        ("pre", (64, d)),
    ):
        data = raw[name]
        if data.shape != shape or not np.isfinite(data).all():
            raise ValueError(f"Invalid training field {name}")
    if (raw["norm"] <= 0).any():
        raise ValueError("Expected positive state norms")
    for data, shape in (
        (prior["basis"], (8, 4, d)),
        (prior["coef"], (8, 3, 2, 56, 4)),
        *((arrays[key], (3, 64)) for key in ("minimum", "maximum", "zero", "one")),
    ):
        if (
            data.shape != shape
            or data.dtype != np.float64
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid frozen basis, coefficients or extrema")
    if prior["coef"][:, :2, :, :, 1:].any():
        raise ValueError("Expected scalar direct maps")
    return d


def verify(raw, group, prior, arrays):
    """Enclose the minimum and maximum using only nonexpansiveness of projection."""
    group = np.asarray(group)
    d = _validate(raw, group, prior, arrays)
    x, z, jac, base, norm = (
        raw[key].astype(np.float64) for key in ("x", "z", "pre", "base", "norm")
    )
    mesh = np.linspace(0, 1, INTERVALS + 1)[None, :, None]
    low, high, zero, one, tolerance = (np.empty((3, 64)) for _ in range(5))
    for fold, basis in enumerate(prior["basis"]):
        held = group == fold
        train = ~held
        np.testing.assert_allclose(basis @ basis.T, np.eye(4), atol=1e-8, rtol=0)
        sigma = np.linalg.norm(jac[train] @ basis.T) / np.sqrt(train.sum())
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Degenerate training projection")
        radius = 0.05 * sigma * norm[held, None]
        for path, f in enumerate((x, z, x)):
            g = jac[held] @ basis.T / sigma if path == 2 else np.ones((held.sum(), 1))
            coeff = prior["coef"][fold, path, 0, :, : g.shape[1]]
            # Both terms use the original full map. Only held r is rescaled.
            common = f[held, :d] @ f[train, :d].T + np.outer(f[held, -1], f[train, -1])
            relation = f[held, d:-1] @ f[train, d:-1].T
            v, w = common @ coeff, relation @ coeff
            move = v[:, None, :] + mesh * w[:, None, :]
            length = np.linalg.norm(move, axis=2)
            factor = radius / np.maximum(radius, length)
            scores = base[held, None] + factor * np.einsum("ijk,ik->ij", move, g)
            if not np.isfinite(scores).all():
                raise ArithmeticError("Nonfinite grid replay")
            zero[path, held], one[path, held] = scores[:, 0], scores[:, -1]
            low[path, held], high[path, held] = scores.min(1), scores.max(1)
            tolerance[path, held] = (
                np.linalg.norm(w, axis=1) * np.linalg.norm(g, axis=1) / (2 * INTERVALS)
            )

    endpoints = np.stack((arrays["zero"], arrays["one"]))
    endpoint_error = float(abs(endpoints - np.stack((zero, one))).max())
    if endpoint_error > ROUNDING:
        raise ValueError("Frozen endpoints disagree with the grid")
    if "scores" in prior:
        np.testing.assert_allclose(one, prior["scores"][:, 0, 2], atol=ROUNDING, rtol=0)
    # Each continuous extremum lies within half a grid interval of a sample.
    # The sample minimum bounds the minimum from above, and vice versa.
    lower = np.stack((low - tolerance, high)) - ROUNDING
    upper = np.stack((low, high + tolerance)) + ROUNDING
    extrema = np.stack((arrays["minimum"], arrays["maximum"]))
    if (
        not np.isfinite(tolerance).all()
        or (extrema < lower).any()
        or (extrema > upper).any()
        or (extrema[0] > extrema[1]).any()
        or (extrema[0] > endpoints.min(0) + ROUNDING).any()
        or (extrema[1] < endpoints.max(0) - ROUNDING).any()
    ):
        raise ValueError("Frozen extrema violate the grid enclosure")
    diagnostics = {
        "reproduced": True,
        "intervals": INTERVALS,
        "maxTolerance": float(tolerance.max()),
        "maxEndpointError": endpoint_error,
        "maxGridDeviation": float(abs(extrema - np.stack((low, high))).max()),
    }
    return diagnostics, lower, upper
