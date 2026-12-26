"""Compile learned order-sensitive and group-protection tables into one lookup."""

import torch
from torch import nn

from research.runtime.rtm_split_trust import keys


class EarlyTrust(nn.Module):
    def __init__(self, order, protected):
        super().__init__()
        if (
            order.shape != (576,)
            or protected.shape != (288,)
            or not all(
                t.is_floating_point() and ((t >= 0) & (t <= 1)).all()
                for t in (order, protected)
            )
        ):
            raise ValueError("Invalid fitted tables")
        repeated = protected.repeat_interleave(2)
        early_sensitive = torch.arange(576, device=order.device) // 2 % 4 == 1
        self.register_buffer("rates", torch.where(early_sensitive, order, repeated))
        self.register_buffer("protected", repeated)

    def forward(self, shared, fixed, pred, coarse=False):
        idx = keys(shared, fixed, pred)
        table = self.protected if coarse else self.rates
        return fixed + table[idx] * (pred - fixed)
