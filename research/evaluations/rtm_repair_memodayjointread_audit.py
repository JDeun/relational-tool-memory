"""Reconstruct the eleven joint-reader score grids from separate affine terms."""

import numpy as np


def _fold(heads, name, size):
    loc, sd, w, bias = (
        np.asarray(heads[f"{name}_{key}"], dtype=np.float64)
        for key in ("loc", "sd", "w", "bias")
    )
    if (
        any(a.shape != (2, size) for a in (loc, sd, w))
        or bias.shape != (2,)
        or not (sd > 0).all()
    ):
        raise ValueError(f"Invalid {name} coefficients")
    slope = w / sd
    return slope, bias - (loc * slope).sum(-1)


def _dot(value, slope):
    # Every consecutive English-Korean pair has four report pairs per language.
    return np.einsum("bltd,ld->blt", value.reshape(32, 2, 4, -1), slope)


def audit(raw, heads, legacy, scores):
    """Check all scores and their binary signs for a single frozen backbone."""
    x, z = (np.asarray(raw[key], dtype=np.float64) for key in ("x", "z"))
    width = x.shape[-1]
    if (
        x.shape != (2, 64, 4, width)
        or z.shape != x.shape
        or raw["combined"].shape != (2, 9, 64, 4, width)
        or raw["off"].shape != (64, 4, width)
        or scores.shape != (11, 9, 16, 16)
        or scores.dtype != np.float64
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Unexpected joint-reader grid")

    names = ("insidePair", "blockPair", "productPair", "duplicate", "distance")
    joint = {name: _fold(heads, name, 2 * width) for name in names}
    single = {name: _fold(legacy, name, width) for name in ("inside", "avgX", "avgZ")}

    def residual(name, mean, output):
        # The original head reads [mean, output - mean]. Apply its two halves
        # directly to the unmodified states instead of reconstructing the input.
        weights, offset = joint[name]
        left, right = np.split(weights, 2, axis=-1)
        return _dot(mean, left - right) + _dot(output, right) + offset[:, None]

    def original(name, value):
        slope, offset = single[name]
        return _dot(value, slope) + offset[:, None]

    erased = residual("insidePair", x.mean(0), raw["off"].astype(np.float64))
    fixed = residual("insidePair", x.mean(0), raw["combined"][0, 4].astype(np.float64))
    duplicate, intercept = joint["duplicate"]
    duplicate = duplicate.reshape(2, 2, width).sum(1)
    distance, bias = joint["distance"]
    gap = _dot(abs(x[0] - x[1]), distance[:, width:])
    expected = np.empty_like(scores)
    for j in range(9):
        mean = (j * x[0] + (8 - j) * x[1]) / 8
        block = (j * z[0] + (8 - j) * z[1]) / 8
        inside, product = raw["combined"][:, j].astype(np.float64)
        values = (
            residual("insidePair", mean, inside),
            residual("blockPair", mean, block),
            residual("productPair", mean, product),
            _dot(mean, duplicate) + intercept[:, None],
            _dot(mean, distance[:, :width]) + j * (8 - j) / 64 * gap + bias[:, None],
            residual("insidePair", mean, block),
            erased,
            original("inside", inside),
            original("avgX", mean),
            original("avgZ", block),
            fixed,
        )
        expected[:, j] = np.stack(values).reshape(11, 16, 16)

    np.testing.assert_allclose(scores, expected, atol=1e-9, rtol=0, equal_nan=False)
    np.testing.assert_array_equal(scores > 0, expected > 0)
    return float(np.max(abs(scores - expected)))
