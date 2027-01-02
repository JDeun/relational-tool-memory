"""Endpoint orientation after a directional write and its scalar equivalent."""

from collections.abc import Mapping

import numpy as np


def _array(x, shape, dtype, name):
    if (
        type(x) is not np.ndarray
        or x.shape != shape
        or x.dtype != dtype
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Invalid {name}")


def _direct(h, axis, bias, amount, eps):
    """Use only x.x, x.axis and axis.axis for the displaced projection."""
    square = np.sum(h * h, axis=-1)
    dot = h @ axis
    axis_square = np.sum(axis * axis)
    denom = np.maximum(np.sqrt(axis_square), eps)
    projected = dot + amount * (axis_square / denom)
    # For an axis shorter than eps, the normalized direction is shorter
    # than one. Its squared length must remain in the quadratic term.
    mixed = amount * (dot / denom)
    distance = (
        square + mixed + mixed + amount * amount * (axis_square / (denom * denom))
    )
    length = np.sqrt(np.maximum(distance, h.dtype.type(0)))
    return projected / np.maximum(length, eps) + bias


def _compute(h, theta, scale, dtype):
    x = h.astype(dtype, copy=False)
    axis = theta[:-1].astype(dtype, copy=False)
    bias = dtype(theta[-1])
    eps = dtype(1e-12)
    norms = np.linalg.norm(x, axis=-1)
    amount = (
        dtype(0.05) * norms.min(axis=1, keepdims=True) * scale.astype(dtype, copy=False)
    )
    direct = _direct(x, axis, bias, amount, eps)

    direction = axis / np.maximum(np.linalg.norm(axis), eps)
    delta = amount[..., None] * direction
    moved = np.where((amount != 0)[..., None], x + delta, x)
    unit = moved / np.maximum(np.linalg.norm(moved, axis=-1, keepdims=True), eps)
    edited = unit @ axis + bias
    return edited, direct, delta, norms


def apply(h, theta, scale):
    """Return FP64 and independently evaluated FP32 readouts for paired states."""
    if type(h) is not np.ndarray or h.ndim != 3 or not h.size or h.shape[1] != 2:
        raise ValueError("Expected nonempty paired endpoint states")
    n, _, width = h.shape
    _array(h, (n, 2, width), np.float32, "states")
    _array(theta, (width + 1,), np.float32, "orientation")
    _array(scale, (n, 2), np.float64, "signed scale")
    if (np.abs(scale) > 1).any():
        raise ValueError("Signed scale must lie in [-1,1]")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        edited, direct, delta, norms = _compute(h, theta, scale, np.float64)
        edited32, direct32, _, _ = _compute(h, theta, scale, np.float32)
    result = {
        "edited": edited,
        "direct": direct,
        "delta": delta,
        "norms": norms,
        "edited32": edited32,
        "direct32": direct32,
    }
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ArithmeticError("Nonfinite directional result")
    return result


def audit(result):
    """Require FP64 numerical and decision parity. Describe FP32 drift separately."""
    if not isinstance(result, Mapping) or not result:
        raise ValueError("Expected directional arrays")
    delta = result.get("delta")
    if (
        type(delta) is not np.ndarray
        or delta.ndim != 3
        or not delta.size
        or delta.shape[1] != 2
    ):
        raise ValueError("Expected paired write vectors")
    n = delta.shape[0]
    _array(delta, delta.shape, np.float64, "delta")
    for name in ("edited", "direct", "norms", "edited32", "direct32"):
        _array(
            result.get(name),
            (n, 2),
            np.float32 if name.endswith("32") else np.float64,
            name,
        )
    if (result["norms"] < 0).any():
        raise ValueError("Invalid endpoint norms")

    report = {"pairs": n, "endpoints": 2 * n}
    for bits, tag in (("64", ""), ("32", "32")):
        a, b = result["edited" + tag], result["direct" + tag]
        report["maxAbsError" + bits] = float(
            np.abs(a.astype(np.float64) - b.astype(np.float64)).max()
        )
        report["different" + bits] = int(np.count_nonzero(a != b))
        report["signMismatches" + bits] = int(
            np.count_nonzero(np.sign(a) != np.sign(b))
        )
        report["positiveMismatches" + bits] = int(np.count_nonzero((a > 0) != (b > 0)))
        report["thresholdMismatches" + bits] = int(
            np.count_nonzero((np.abs(a) >= 0.25) != (np.abs(b) >= 0.25))
        )
    if not np.allclose(result["direct"], result["edited"], atol=2e-11, rtol=2e-11):
        raise ArithmeticError("FP64 scalar and edited readouts differ")
    if report["signMismatches64"] or report["thresholdMismatches64"]:
        raise ArithmeticError("FP64 sign or threshold mismatch")
    for name in ("edited", "direct"):
        report["max" + name.capitalize() + "32vs64"] = float(
            np.abs(result[name + "32"].astype(np.float64) - result[name]).max()
        )
    return report
