"""Signed, low-rank predictor of absolute layer-19 endpoint states."""

import numpy as np
import torch
from rtm_repair_memodaydory_probe_model import _checked


def _unit(x):
    # Retain true zeros, and avoid overflow when squaring large FP32 inputs.
    scale = x.abs().amax(dim=1, keepdim=True)
    scaled = x / torch.where(scale == 0, 1.0, scale)
    length = torch.linalg.vector_norm(scaled, dim=1, keepdim=True)
    return scaled / torch.where(length == 0, 1.0, length)


def _shape(h):
    if (
        not isinstance(h, torch.Tensor)
        or h.ndim != 2
        or not h.shape[1]
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError("Expected eight FP32 endpoint rows")
    _checked(h, (8, h.shape[1]))
    return h.shape


@torch.no_grad()
def transform(h, heads):
    """Predict both conditional endpoints without materializing a dense map."""
    _, d = _shape(h)
    specs = {
        "center": (2, d),
        "residual": (2, d),
        "left": (2, d, 8),
        "right": (2, 8, d),
        "scale": (2,),
    }
    weights = {}
    for key, shape in specs.items():
        v = heads.get(key)
        if (
            not isinstance(v, np.ndarray)
            or v.dtype != np.float32
            or v.shape != shape
            or not np.isfinite(v).all()
        ):
            raise ValueError("Invalid transform coefficient: " + key)
        weights[key] = torch.from_numpy(np.ascontiguousarray(v))
    if (weights["scale"] < 0).any():
        raise ValueError("Negative target length")
    x = _unit(h)

    def predict(i):
        z = (x - weights["center"][i]) @ weights["left"][i]
        change = weights["residual"][i] + z @ weights["right"][i]
        state = _unit(x + change) * weights["scale"][i]
        return _checked(state, h.shape)

    return predict(0), predict(1)


@torch.no_grad()
def mix(plus, minus, q):
    """Interpolate two FP32 predictions using one signed reliability per row."""
    shape = _shape(plus)
    _checked(minus, shape)
    if (
        not isinstance(q, np.ndarray)
        or q.shape != (8,)
        or q.dtype.kind not in "fi"
        or not np.isfinite(q).all()
        or (q < -1).any()
        or (q > 1).any()
    ):
        raise ValueError("Require eight signed signals in [-1, 1]")
    signal = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32))[:, None]
    return _checked((plus + minus) * 0.5 + signal * ((plus - minus) * 0.5), shape)


@torch.no_grad()
def routes(h, heads, signals):
    """Produce all Grid.audit branches from the same two learned transforms."""
    plus, minus = transform(h, heads)
    q = signals["q"]
    positive = mix(plus, minus, q)
    return {
        "positive": positive,
        "reverse": mix(plus, minus, -q),
        "erase": mix(plus, minus, np.zeros_like(q)),
        "reapply": mix(plus, minus, signals["restored"]),
        "single": mix(plus, minus, signals["single"]),
        "corrected": mix(plus, minus, signals["bad"]),
        "plus": plus,
        "minus": minus,
    }
