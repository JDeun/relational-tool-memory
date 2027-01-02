"""Model-side raw evidence and joined relationship with a learned residual write."""

import torch
from torch import nn


class Memory(nn.Module):
    def __init__(self, obs):
        super().__init__()
        for k in ("loc", "sd", "slopes", "bias"):
            self.register_buffer(k, torch.as_tensor(obs[k], dtype=torch.float32))
        scale, coef = [
            torch.as_tensor(obs[k], dtype=torch.float32) for k in ("scale", "coef")
        ]
        unit = scale * coef / coef.square().sum(1, keepdim=True)
        if (self.sd <= 0).any() or not torch.isfinite(unit).all():
            raise ValueError("Invalid head")
        self.register_buffer("unit", unit)
        self.register_buffer("first", torch.empty(2, 64, 2, dtype=torch.long))
        self.register_buffer("second", torch.empty(2, 64, 2, 2, dtype=torch.long))
        self.register_buffer("relation", torch.zeros(2, 64))
        self.ready = False

    def update(self, first, second):
        if (
            first.shape != self.first.shape
            or second.shape != self.second.shape
            or first.dtype != torch.long
            or second.dtype != torch.long
        ):
            raise ValueError("Bad evidence layout")
        keys, actions = second.unbind(-1)
        match = first.unsqueeze(-1) == keys.unsqueeze(-2)
        if (
            not (match.sum(-1) == 1).all()
            or not (match.sum(-2) == 1).all()
            or not ((actions == 1) | (actions == 0)).all()
        ):
            raise ValueError("Join must be one to one")
        joined = (match * actions.unsqueeze(-2)).sum(-1)
        diff = joined[..., 1] - joined[..., 0]
        if not (diff.abs() == 1).all():
            raise ValueError("Need observations of different actions")
        self.first.copy_(first)
        self.second.copy_(second)
        self.relation.copy_(diff)
        self.ready = True

    def read(self, x, lang):
        z = (x - self.loc[lang]) / self.sd[lang]
        return torch.bmm(z.unsqueeze(1), self.slopes[lang]).squeeze(1) + self.bias[lang]

    def forward(self, x, slot=None, tenant=None, *, simple=False):
        if slot is None and tenant is None:
            return x
        if (
            not self.ready
            or tenant not in (0, 1)
            or slot is None
            or torch.any((slot < 0) | (slot >= 64))
        ):
            raise ValueError("Unbound source")
        lang = slot % 2
        f, b = self.read(x, lang).unbind(-1)
        sign = self.relation[tenant, slot]
        delta = (sign - 1) * f if simple else sign * f - b
        return x + delta[:, None] * self.unit[lang]
