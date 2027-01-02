"""Independent FP64 replay of the adaptive residual and the eight live readers."""

import numpy as np


def _tensor(source, key, shape, fp32=True):
    value = source[key]
    if (
        value.shape != shape
        or (value.dtype != np.float32 if fp32 else value.dtype.kind != "f")
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"Invalid writer tensor {key}")
    return value


def _reader(heads, key, width):
    fields = [
        _tensor(heads, f"{key}_{part}", (2, width), False).astype(float)
        for part in ("loc", "sd", "w")
    ]
    bias = _tensor(heads, f"{key}_bias", (2,), False).astype(float)
    if (fields[1] <= 0).any():
        raise ValueError(f"Invalid scales in {key}")
    return (*fields, bias)


def check(raw, training, heads):
    """Reconstruct writes from X and project observed and counterfactual states."""
    width = raw["x"].shape[-1]
    shape = (64, 4, width)
    x, z = [_tensor(raw, k, (2, *shape)) for k in ("x", "z")]
    moved = _tensor(raw, "moved", (2, 9, *shape))
    change = _tensor(raw, "change", (9, *shape))
    pred = _tensor(raw, "pred", (8, 9, 16, 16))
    a, b = [_tensor(training, k, (3, width, 4)).astype(float) for k in "AB"]
    v, u = [_tensor(training, k, (3, 4, width)).astype(float) for k in "VU"]
    readers = [_reader(heads, key, width) for key in ("avgX", "avgZ")]
    result = np.empty((8, 9, 64, 4))
    for lang in (0, 1):
        (loc, sx, wx, bx), (center, sz, wz, bz) = [
            tuple(field[lang] for field in reader) for reader in readers
        ]
        rows = slice(lang, None, 2)
        xl, xr = x[:, rows].astype(float)
        zl, zr = z[:, rows].astype(float)
        dx, dz = (xl - xr) / 2, (zl - zr) / 2
        mx, mz = (xl + xr) / 2, (zl + zr) / 2
        # All three writers condition on X. Use 2*sigmoid(t) = 1+tanh(t/2).
        diff = (dx / sx).reshape(-1, width)
        context = ((mx - loc) / sx).reshape(-1, width)
        rank = np.tanh(diff @ a) * (1 + np.tanh(context @ b / 2))
        confident = (rank @ v).reshape(3, 32, 4, width)
        uncertain = (rank @ u).reshape(3, 32, 4, width)

        # Separate the contribution of each shift from the frozen affine midpoint.
        base_x = (mx - loc) @ (wx / sx) + bx
        base_z = (mz - center) @ (wz / sz) + bz
        slope_x, slope_z = dx @ (wx / sx), dz @ (wz / sz)
        for tick, s in enumerate(np.linspace(-1, 1, 9)):
            internal, direct_x, direct_z = confident + (1 - abs(s)) * uncertain
            shift = s * (dx + sx * internal)
            np.testing.assert_allclose(
                change[tick, rows], shift, rtol=0, atol=0.001, equal_nan=False
            )
            out = result[:, tick, rows]
            out[:2] = (moved[:, tick, rows] - center) @ (wz / sz) + bz
            out[2] = base_z
            out[5] = base_x + s * slope_x
            out[6] = base_z + s * slope_z
            out[3] = out[5] + s * (direct_x @ wx)
            out[4] = out[6] + s * (direct_z @ wz)
            out[7] = base_z + shift @ (wz / sz)
    expected = result.reshape(pred.shape)
    np.testing.assert_allclose(pred, expected, atol=1e-4, rtol=0, equal_nan=False)
    np.testing.assert_array_equal(pred > 0, expected > 0)
    return np.max(np.abs(pred - expected), axis=(1, 2, 3))
