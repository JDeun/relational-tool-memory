"""A shared rank-16 residual prediction of layer 12 from layer 6."""

import numpy as np
import torch

RANK = 16


def fit(x, z):
    """Fit in FP64 and export only the FP32 factors and mean target norm."""
    if (
        any(
            not isinstance(h, np.ndarray)
            or h.ndim != 2
            or min(h.shape) == 0
            or h.dtype != np.float32
            or not np.isfinite(h).all()
            for h in (x, z)
        )
        or x.shape != z.shape
    ):
        raise ValueError("Expected aligned finite FP32 endpoints")
    source, target = x.astype(np.float64), z.astype(np.float64)
    sx = np.linalg.norm(source, axis=1, keepdims=True)
    sz = np.linalg.norm(target, axis=1, keepdims=True)
    source /= np.where(sx == 0, 1.0, sx)
    target /= np.where(sz == 0, 1.0, sz)
    target -= source
    center = source.mean(axis=0)
    residual = target.mean(axis=0)
    u, s, vh = np.linalg.svd(source - center, full_matrices=False)
    k = min(RANK, len(s))
    d = x.shape[1]
    left = np.zeros((d, RANK))
    right = np.zeros((RANK, d))
    left[:, :k] = vh[:k].T
    gain = s[:k] / (1.0 + s[:k] ** 2)
    right[:k] = gain[:, None] * (u[:, :k].T @ (target - residual))
    with np.errstate(over="raise", invalid="raise"):
        params = {
            "center": center.astype(np.float32),
            "residual": residual.astype(np.float32),
            "left": left.astype(np.float32),
            "right": right.astype(np.float32),
            "scale": np.asarray(sz.mean(), dtype=np.float32),
        }
    if not all(np.isfinite(v).all() for v in params.values()):
        raise ArithmeticError("Unrepresentable FP32 coefficients")
    return params


def _valid(t, shape):
    return (
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and t.device.type == "cpu"
        and t.dtype == torch.float32
        and t.shape == shape
        and bool(torch.isfinite(t).all())
    )


def _unit(h):
    maximum = h.abs().amax(dim=1, keepdim=True)
    scaled = h / torch.where(maximum == 0, 1.0, maximum)
    length = torch.linalg.vector_norm(scaled, dim=1, keepdim=True)
    return scaled / torch.where(length == 0, 1.0, length)


@torch.no_grad()
def apply(x, weights):
    """Predict the target state with FP32 CPU operations and zero-safe norms."""
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or min(x.shape) == 0
        or not _valid(x, x.shape)
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError("Expected finite CPU FP32 endpoints without autocast")
    d = x.shape[1]
    shapes = {
        "center": (d,),
        "residual": (d,),
        "left": (d, RANK),
        "right": (RANK, d),
        "scale": (),
    }
    if not isinstance(weights, dict) or weights.keys() != shapes.keys():
        raise ValueError("Unexpected bridge weights")
    w = {}
    for key, shape in shapes.items():
        v = weights[key]
        if isinstance(v, (np.ndarray, np.float32)):
            if v.dtype != np.float32:
                raise ValueError("Expected FP32 coefficients")
            v = torch.as_tensor(v, device="cpu")
        if not _valid(v, shape):
            raise ValueError("Invalid bridge coefficient " + key)
        w[key] = v
    if w["scale"] < 0:
        raise ValueError("Negative target norm")
    unit = _unit(x)
    change = ((unit - w["center"]) @ w["left"]) @ w["right"]
    out = w["scale"] * _unit(unit + w["residual"] + change)
    if not torch.isfinite(out).all():
        raise ArithmeticError("Nonfinite bridge prediction")
    return out
