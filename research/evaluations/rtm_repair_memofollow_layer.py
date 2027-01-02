"""Four conditional writes with the same parameter budget for three placements."""

import torch
from torch import nn


class Follow(nn.Module):
    def __init__(self, width, amount_only=False):
        super().__init__()
        self.amount_only = amount_only
        self.read = nn.ModuleList(nn.Linear(n, 12) for n in (2, 2, 1, 12))
        self.write = nn.ModuleList(nn.Linear(12, width, bias=False) for _ in range(4))
        for w in self.write:
            nn.init.normal_(w.weight, std=0.08)

    def inputs(self, z):
        if z.ndim != 2 or z.shape[-1] != 9:
            raise ValueError(
                "Expected five signed observations and four text coefficients"
            )
        x = z[:, :4] if not self.amount_only else torch.zeros_like(z[:, :4])
        q = z[:, 4:5]
        # When the two signs disagree, the service changed.
        main = -x[:, 0:1] * x[:, 1:2]
        partner = -x[:, 2:3] * x[:, 3:4]
        state = torch.cat([q, main, partner, main * partner], -1)
        belief = z[:, 5:]
        return x[:, :2], x[:, 2:], q, torch.cat([belief, state, belief * state], -1)

    def forward(self, z, drop=None):
        if drop not in (None, "joint", "individual"):
            raise ValueError("Unknown ablation")
        values = torch.stack(
            [
                b(a(x).tanh()).tanh()
                for a, b, x in zip(self.read, self.write, self.inputs(z), strict=True)
            ],
            1,
        )
        if drop is not None:
            joint = torch.arange(4, device=z.device) == 3
            values = values.masked_fill(
                (joint if drop == "joint" else ~joint)[None, :, None], 0
            )
        return values
