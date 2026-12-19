"""Calibrated agreement across candidate cause orders, conditioned on duration evidence."""

import torch
from torch import nn

from research.runtime.rtm_order_trust import features


class DurationOrder(nn.Module):
    def __init__(self, point):
        super().__init__()
        q = torch.as_tensor(point, dtype=torch.float64).detach().clone()
        if q.shape != (2, 25) or not ((q >= 0) & (q <= q[:, :1]) & (q <= 1)).all():
            raise ValueError("Two regimes with 0 <= order <= common <= 1 required")
        self.register_buffer("point", q)

    def forward(self, context, z, odds, short):
        if (
            short.dtype != torch.bool
            or short.shape != z.shape[-1:]
            or odds.shape != z.shape
            or not ((odds >= 0) & (odds <= 1)).all()
        ):
            raise ValueError("Invalid duration or reference forecast")
        keys, mean = features(context, z)
        group = (~short).long()
        common = self.point[group, 0]
        amount = self.point[group, keys + 1]
        return (1 - common) * odds + (common - amount) * mean + amount * z
