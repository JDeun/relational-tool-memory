"""Calibrate a switch using only previously intact cause bindings."""

import torch


def margin(scores):
    """Positive only if a unique alternative beats the received order and its rival."""
    if (
        scores.ndim != 2
        or scores.shape[0] != 3
        or not scores.is_floating_point()
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("Expected three finite scores per write")
    other, index = scores[1:].max(0)
    rival = torch.maximum(scores[0], scores[1:].amin(0))
    return other - rival, index + 1


def calibrate(clean):
    gap, _ = margin(clean)
    if not gap.numel():
        raise ValueError("No intact examples")
    # Strict comparison leaves at most floor(n/1000) false changes on clean.
    return float(torch.topk(gap, len(gap) // 1000 + 1).values[-1].clamp_min(0))


def decide(scores, threshold):
    if not 0 <= threshold < float("inf"):
        raise ValueError("Need a finite nonnegative threshold")
    gap, candidate = margin(scores)
    return torch.where(gap > threshold, candidate, 0)
