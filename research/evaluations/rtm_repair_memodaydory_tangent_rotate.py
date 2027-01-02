"""Rotate the residual orthogonal to a normalized linear readout."""

import math

import numpy as np
import torch


def _scaled(x):
    # Work at unit dynamic range before forming products or squared norms.
    peak = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak == 0, 1.0, peak)
    return x / scale, scale


def _unit(x):
    length = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x / torch.where(length == 0, 1.0, length), length


def _remove(x, axis):
    return x - (x * axis).sum(dim=-1, keepdim=True) * axis


def rotate(h, theta, vector, scale):
    """Return FP32 or FP64 CPU rows rotated by 0.05 * scale radians.

    The bias does not define a direction. Both projections use a second
    orthogonalization pass. Residuals within 64 input epsilons of their
    source length are treated as numerically degenerate. The active branch
    remains differentiable with respect to the common vector.
    """
    if (
        not isinstance(h, torch.Tensor)
        or h.ndim != 2
        or not h.numel()
        or h.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Expected nonempty FP32 or FP64 rows")
    n, d = h.shape
    for x, shape in ((h, (n, d)), (theta, (d + 1,)), (vector, (d,)), (scale, (n,))):
        if (
            not isinstance(x, torch.Tensor)
            or x.layout != torch.strided
            or x.device.type != "cpu"
            or x.dtype != h.dtype
            or x.shape != shape
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Expected finite matching CPU tensors")
    if (scale.abs() > 1).any():
        raise ValueError("Expected signed scales in [-1, 1]")

    x, magnitude = _scaled(h.double())
    normal, normal_length = _unit(_scaled(theta[:-1].double())[0])
    v, _ = _scaled(vector.double())
    b = _remove(_remove(x, normal), normal)
    axis, radius = _unit(b)
    tangent = v
    for _ in range(2):
        tangent = _remove(_remove(tangent, normal), axis)
    t, length = _unit(tangent)
    tolerance = 64 * torch.finfo(h.dtype).eps
    active = (
        (scale[:, None] != 0)
        & (d >= 3)
        & (normal_length > 0)
        & (radius > tolerance * torch.linalg.vector_norm(x, dim=1, keepdim=True))
        & (length > tolerance * torch.linalg.vector_norm(v))
    )
    angle = 0.05 * scale.double()[:, None]
    # cos(angle) - 1 in a form that remains accurate near zero. Keeping the
    # original row as the summand avoids reconstructing its parallel part.
    offset = -2 * torch.sin(angle / 2).square() * b + torch.sin(angle) * radius * t
    result = torch.where(active, (h.double() + magnitude * offset).to(h.dtype), h)
    if not torch.isfinite(result).all():
        raise ArithmeticError("Rotation exceeds the representable range")
    return result


def reference(h, theta, vector, scale):
    """Independent FP64 NumPy replay by thin QR of [normal, row, vector]."""
    if type(h) is not np.ndarray or h.ndim != 2 or not h.size:
        raise ValueError("Expected nonempty state rows")
    n, d = h.shape
    for x, shape in ((h, (n, d)), (theta, (d + 1,)), (vector, (d,)), (scale, (n,))):
        if (
            type(x) is not np.ndarray
            or x.dtype != np.float64
            or x.shape != shape
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected finite matching FP64 arrays")
    if (np.abs(scale) > 1).any():
        raise ValueError("Expected signed scales in [-1, 1]")

    result = h.copy()
    head_peak = np.max(np.abs(theta[:-1]))
    vector_peak = np.max(np.abs(vector))
    if d < 3 or head_peak == 0 or vector_peak == 0:
        return result
    a = theta[:-1] / head_peak
    v = vector / vector_peak
    tolerance = 64 * np.finfo(np.float64).eps
    for i, row in enumerate(h):
        peak = np.max(np.abs(row))
        if not peak or not scale[i]:
            continue
        x = row / peak
        q, r = np.linalg.qr(np.column_stack((a, x, v)), mode="reduced")
        if abs(r[1, 1]) <= tolerance * np.linalg.norm(x) or abs(
            r[2, 2]
        ) <= tolerance * np.linalg.norm(v):
            continue
        angle = 0.05 * scale[i]
        # Fix the sign ambiguity of the third QR column using its diagonal.
        turned = np.array(
            [
                r[0, 1],
                r[1, 1] * math.cos(angle),
                abs(r[1, 1]) * math.sin(angle) * np.sign(r[2, 2]),
            ]
        )
        result[i] = peak * (q @ turned)
    if not np.isfinite(result).all():
        raise ArithmeticError("Rotation exceeds the representable range")
    return result
