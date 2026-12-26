"""Center a correction on the same read under cyclic misbinding of three causes."""

import torch


def cause_residual(anchor, original, forward, backward):
    """Return a bounded prediction. All four tensors must use the same observations."""
    for value in (anchor, original, forward, backward):
        if (
            value.shape != anchor.shape
            or value.device != anchor.device
            or value.dtype != anchor.dtype
            or not value.is_floating_point()
        ):
            raise ValueError("Expected aligned floating probabilities")
        if (
            not torch.isfinite(value).all()
            or (value < -1e-12).any()
            or (value > 1 + 1e-12).any()
        ):
            raise ValueError("Probability outside [0, 1]")
    residual = ((original - forward) + (original - backward)) / 3
    return (anchor + residual).clamp(0, 1)
