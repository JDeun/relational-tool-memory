"""Peer agreement with prior receipts, added to a fixed eight-policy memory."""

import math

import torch
from rtm_repair_memodaycohort_layer import Memory, make_state
from torch import nn

__all__ = ["Memory", "Router", "feature", "fit", "make_state"]


def feature(x):
    """Use only peers' probe agreement to scale each changed policy's old vote."""
    if x.shape[-2:] != (8, 5) or not x.is_floating_point():
        raise ValueError("Expected a floating (..., 8, 5) observation state")
    h = x[..., :2].mean(-1) * x[..., 2]
    # Recover the exact signed count even after promotion from float32.
    votes = torch.round(3 * x[..., 4])
    agreement = h * votes
    return h * (agreement.sum(-1, keepdim=True) - agreement)


@torch.no_grad()
def fit(base, feature, target):
    """Minimize mean BCE in a single bounded coefficient using its derivative."""
    z, f, y = (
        torch.as_tensor(a, device="cpu", dtype=torch.float64)
        for a in (base, feature, target)
    )
    if (
        z.shape != f.shape
        or z.shape != y.shape
        or not z.numel()
        or not torch.isfinite(z).all()
        or not torch.isfinite(f).all()
        or not ((y == 0) | (y == 1)).all()
    ):
        raise ValueError("Expected aligned finite logits, features and binary outcomes")

    def gradient(coefficient):
        return ((torch.sigmoid(z + coefficient * f) - y) * f).mean().item()

    # Constant objective when no observation has a usable peer.
    if not f.any():
        return 0.0
    low, high = -4.0, 4.0
    if gradient(low) >= 0:
        return low
    if gradient(high) <= 0:
        return high
    for _ in range(60):
        mid = (low + high) / 2
        slope = gradient(mid)
        if slope > 0:
            high = mid
        elif slope < 0:
            low = mid
        else:
            low = high = mid
    return (low + high) / 2


class Router(nn.Module):
    """Read a private snapshot of the latest group observations."""

    def __init__(self, net: Memory, coefficient: float):
        super().__init__()
        if not math.isfinite(coefficient):
            raise ValueError("Expected a finite coefficient")
        self.net = net
        param = next(net.parameters())
        self.register_buffer("coefficient", param.new_tensor(float(coefficient)))
        self.register_buffer("state", None, persistent=False)

    def write(self, x):
        state = torch.as_tensor(
            x, device=self.coefficient.device, dtype=self.coefficient.dtype
        )
        if state.shape[-2:] != (8, 5):
            raise ValueError("Expected observation state shaped (..., 8, 5)")
        self.state = state.detach().clone()

    @torch.no_grad()
    def forward(self, mode="aligned"):
        if self.state is None:
            raise RuntimeError("Write observations before routing")
        if mode == "aligned":
            return self.net(self.state, "full") + self.coefficient * feature(self.state)
        if mode not in ("off", "full"):
            raise ValueError("Expected aligned, full or off mode")
        return self.net(self.state, mode)
