"""Frozen layer-42 intervention and three output-only changes on the same read."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_bridge_model import _polarity
from rtm_repair_memodaydory_recall_model import features


@torch.no_grad()
def legacy(h42, heads):
    """Return the learned state displacement and changes for the clean margin."""
    if (
        not isinstance(h42, torch.Tensor)
        or h42.ndim != 2
        or not h42.shape[1]
        or not isinstance(heads, tuple)
        or len(heads) != 5
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError("Expected layer-42 endpoints and five frozen heads")
    d = h42.shape[1]
    relation, theta, vector, direct, mean = heads
    shapes = ((8, d), (2 * d + 2,), (d + 1,), (d,), (d,), ())
    if (
        any(
            not isinstance(x, torch.Tensor)
            or x.device.type != "cpu"
            or x.layout != torch.strided
            or x.shape != shape
            or x.dtype != torch.float32
            or not torch.isfinite(x).all()
            for x, shape in zip((h42, *heads), shapes, strict=True)
        )
        or abs(float(vector.double().norm()) - 1) > 1e-5
    ):
        raise ValueError("Expected finite CPU FP32 inputs and a unit direction")

    raw = features(h42) @ relation
    unit = F.normalize(h42, dim=1, eps=1e-12)
    orientation = unit @ theta[:-1] + theta[-1]
    if not torch.isfinite(raw).all() or not torch.isfinite(orientation).all():
        raise ArithmeticError("Nonfinite layer-42 read")
    gate = torch.where(raw.abs() >= 0.25, raw.clamp(-1, 1), 0.0)
    polarity = _polarity(orientation, gate, gate != 0)
    lengths = h42.norm(dim=1)
    budget = 0.05 * torch.minimum(lengths[::2], lengths[1::2]) * gate.abs()
    amplitude = budget.repeat_interleave(2) * polarity
    # Keep inactive components at positive zero, exactly as in Writer.layer.
    delta = torch.zeros_like(h42)
    active = (amplitude != 0).nonzero().flatten()
    delta[active] = amplitude[active, None] * vector
    result = {
        "delta": delta,
        "gate": gate,
        "amplitude": amplitude,
        "average": amplitude * mean,
        "proxy": amplitude * (unit @ direct),
        "vote": 0.4 * gate.abs().repeat_interleave(2) * polarity,
    }
    if not all(torch.isfinite(x).all() for x in result.values()):
        raise ArithmeticError("Nonfinite layer-42 intervention")
    return result
