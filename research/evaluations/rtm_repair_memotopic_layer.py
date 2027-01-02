"""Four residual writes. Only the joint encoder receives the matched relation."""

import torch
from torch import nn


class Memory(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.router = nn.Parameter(torch.full((6,), 1 / 6))
        self.register_buffer(
            "pairs", torch.triu_indices(5, 5, offset=1), persistent=False
        )
        self.encode = nn.ModuleList(nn.Linear(n, 8) for n in (2, 2, 2, 15))
        self.write = nn.ModuleList(nn.Linear(8, width, bias=False) for _ in range(4))
        for w in self.write:
            nn.init.normal_(w.weight, std=0.08)

    def relation(self, x):
        # Signed agreement within each independent old/new receipt pair.
        score = (x[:, 8:] @ self.router).tanh()
        same = x[:, 4::2][:, :2] * x[:, 5::2][:, :2]
        return ((same[:, 0] + same[:, 1]) + score * (same[:, 0] - same[:, 1])) / 2

    def forward(self, x, drop=None):
        if x.ndim != 2 or x.shape[1] != 14 or drop not in (None, "joint", "individual"):
            raise ValueError("Unexpected memory input")
        joint = torch.cat((x[:, :4], self.relation(x)[:, None]), 1)
        left, right = self.pairs
        features = [x[:, [i, 3]] for i in range(3)] + [
            torch.cat((joint, joint[:, left] * joint[:, right]), 1)
        ]
        values = torch.stack(
            [
                b(a(z).tanh()).tanh()
                for a, b, z in zip(self.encode, self.write, features, strict=True)
            ],
            1,
        )
        if drop is not None:
            mask = torch.arange(4, device=x.device) == 3
            values = values.masked_fill(
                (mask if drop == "joint" else ~mask)[None, :, None], 0
            )
        return values
