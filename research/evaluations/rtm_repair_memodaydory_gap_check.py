"""Scalar verification of synthetic endpoint pairs without Torch."""

from math import hypot, sqrt

import numpy as np


def _clip(v, r):
    length = hypot(*v)
    return tuple(x * r / length for x in v) if length > r else tuple(v)


def predict(row, dtype):
    scale, bias, different, ratio, t = map(float, row)

    def rounded(x):
        return float(dtype(x))

    size = rounded(sqrt(rounded(1 + t * t)))
    u, v = rounded(1 / size), rounded(t / size)
    dx, dy = 1 - u, -v
    dist = hypot(dx, dy)
    cap = 0.05 * min(1.0, ratio * size)
    values = []
    for denom in (2.0, max(dist, 1e-12), hypot(dist, 1 / 16)):
        a, b = scale * dx / denom, scale * dy / denom
        first, second = _clip((a, b), cap)
        (out,) = _clip((b,), cap)
        (strong,) = _clip((b + different * scale,), cap)
        values.append([first, second, 0.0, 0.0, out, strong, dist, cap])
    li = _clip((scale + bias, 0.0), 0.05)
    ri = _clip((scale * u + bias, scale * v), 0.05 * ratio * size)
    return values, [(li[0] - ri[0]) / 2, (li[1] - ri[1]) / 2, 0.0, 0.0]


def verify(rows, values, after):
    if (
        rows.shape != (1128, 5)
        or values.shape != (1128, 3, 8)
        or after.shape != (1128, 4)
        or values.dtype != after.dtype
        or values.dtype not in (np.float32, np.float64)
        or not all(np.isfinite(a).all() for a in (rows, values, after))
    ):
        raise ValueError("Unexpected synthetic trace")
    eps = np.finfo(values.dtype).eps
    expected, old = zip(*(predict(row, values.dtype.type) for row in rows), strict=True)
    np.testing.assert_allclose(values, expected, rtol=6 * eps, atol=eps)
    np.testing.assert_allclose(after, old, rtol=6 * eps, atol=eps)
    scale, bias, extra, ratio, t = rows.T
    v = values.astype(float)
    size = np.linalg.norm(v[:, :, :4], axis=-1)
    gap = v[:, :, 6]
    cap = v[:, :, 7]
    if (
        (size > cap * (1 + 6 * eps)).any()
        or (abs(v[:, :, 4:6]) > cap[:, :, None] * (1 + 6 * eps)).any()
        or (size[:, 2] > 16 * scale * gap[:, 2] * (1 + 6 * eps)).any()
        or np.any(values[t == 0, :, :5])
        or np.any(values[(t == 0) & (extra == 0), :, 5])
    ):
        raise ArithmeticError("Limits or equality failed")
    np.testing.assert_array_equal(values[bias == 0], values[bias != 0])
    np.testing.assert_array_equal(values[extra == 0, :, :5], values[extra == 1, :, :5])
    same = (t == 0) & (ratio != 1)
    post = np.linalg.norm(after.astype(float), axis=1)
    near = (scale == 1 / 32) & (t == 2**-22) & (ratio == 1) & (bias == 0) & (extra == 0)
    if int(near.sum()) != 1:
        raise ValueError("Missing reference")
    effect = after[bias != 0].astype(float) - after[bias == 0].astype(float)
    return {
        "maxAbsoluteError": float(
            max(np.abs(v - expected).max(), np.abs(after - old).max())
        ),
        "sameDirectionUnequalNorm": int(same.sum()),
        "nonzeroAfterClipping": int((post[same] > 0).sum()),
        "nonzeroBeforeClipping": (size[same] > 0).sum(0).tolist(),
        "largestSpuriousNorm": float(post[same].max()),
        "maxAfterBiasChange": float(np.linalg.norm(effect, axis=1).max()),
        "maxStepToCap": (size / cap).max(0).tolist(),
        "maxStepToScaledGap": np.divide(
            size, scale[:, None] * gap, out=np.zeros_like(size), where=gap > 0
        )
        .max(0)
        .tolist(),
        "tinyGap": float(gap[near, 0].item()),
        "tinyStep": size[near][0].tolist(),
    }
