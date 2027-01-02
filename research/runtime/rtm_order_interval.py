"""Trust the inferred order conditionally on its agreement with a common reference."""

import torch
from torch import nn

from research.runtime.rtm_order_trust import features


class OrderInterval(nn.Module):
    def __init__(self, point):
        super().__init__()
        q = torch.as_tensor(point, dtype=torch.float64).detach().clone()
        if q.shape != (2, 2, 25) or not ((q >= 0) & (q <= q[..., :1]) & (q <= 1)).all():
            raise ValueError(
                "Two ranges and regimes with 0 <= order <= common <= 1 required"
            )
        self.register_buffer("point", q)

    def forward(self, context, z, odds, short, invert=False):
        if (
            z.ndim != 2
            or z.shape[0] != 3
            or short.dtype != torch.bool
            or short.shape != z.shape[-1:]
            or odds.shape != z.shape
        ):
            raise ValueError(
                "One reference and regime per set of three orders required"
            )
        if not ((odds >= 0) & (odds <= 1)).all() or not torch.equal(
            odds, odds[:1].expand_as(odds)
        ):
            raise ValueError("The reference cannot depend on order")
        keys, mean = features(context, z)
        lower, upper = torch.aminmax(z, dim=0)
        inside = (lower <= odds[0]) & (odds[0] <= upper)
        group = (~inside if invert else inside).long()
        regime = (~short).long()
        a = self.point[group, regime, 0]
        t = self.point[group, regime, keys + 1]
        return (1 - a) * odds + (a - t) * mean + t * z
