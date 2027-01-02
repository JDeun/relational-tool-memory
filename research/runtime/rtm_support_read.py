"""Continuously attenuate a memory read while retaining the two source records."""

import torch


def retention(log_support):
    """Relative evidence, capped at one. A negative score attenuates the update."""
    if not log_support.is_floating_point() or not torch.isfinite(log_support).all():
        raise ValueError("Invalid log support")
    return torch.exp(log_support.clamp_max(0))


def modulate(features, weight):
    """Keep common inputs and original activations. Recompute the change features."""
    if (
        features.ndim != 3
        or features.shape[-1] != 107
        or weight.shape != features.shape[1:2]
        or not features.is_floating_point()
        or features.dtype != weight.dtype
        or not ((weight >= 0) & (weight <= 1)).all()
    ):
        raise ValueError("Expected aligned, bounded read weights")
    before = features[..., 59:75]
    after = features[..., 75:91]
    w = weight[None, :, None]
    update = torch.where(w == 1, after, torch.lerp(before, after, w))
    return torch.cat([features[..., :75], update, ((update - before) * 100).tanh()], -1)
