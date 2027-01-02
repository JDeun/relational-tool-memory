"""R7108. Signed memory over four past episodes and a bounded answer-state update."""

import torch
from torch import nn


def vote(x):
    return torch.where(x.abs() <= 1e-12, 0.0, x.sign())


def projection(gram, q, signs):
    # q is [slot, channel, query, episode]. Inactive supports have zero mass.
    a = signs.double() / signs.abs().sum(-1, keepdim=True).clamp_min(1)
    a = a[:, None, None, :]
    d = (gram * a).sum(-1)
    den = (d * a.squeeze(2)).sum(-1, keepdim=True)
    center = (d * a.abs().squeeze(2)).sum(-1, keepdim=True)
    numerator = (q * a).sum(-1) - center
    return torch.where(den > 1e-12, numerator / den.clamp_min(1e-12), 0.0).clamp(-1, 1)


class KernelMemory(nn.Module):
    def __init__(self, gram, axis):
        super().__init__()
        if (
            gram.shape != (16, 4, 4, 4)
            or axis.ndim != 1
            or abs(axis.double().norm().item() - 1) > 1e-10
        ):
            raise ValueError("Expected 16 four-episode slots and a unit answer axis")
        self.register_buffer(
            "gram", torch.as_tensor(gram, dtype=torch.double).detach().clone()
        )
        self.register_buffer("axis", axis.double().detach().clone())
        self.register_buffer("receipt", torch.zeros((16, 4), dtype=torch.double))
        self.register_buffer("weight", torch.zeros_like(self.receipt))
        self.register_buffer("variant", torch.arange(4) % 2)

    def replace(self, receipt):
        if (
            receipt.shape != (64,)
            or not ((receipt == 1) | (receipt == -1) | (receipt == 0)).all()
        ):
            raise ValueError("Expected signed receipts")
        signs = receipt.reshape(16, 4)
        if (
            not (signs[:, :2] == -signs[:, 2:]).all()
            or (signs.abs().sum(-1) == 0).any()
        ):
            raise ValueError("Unpaired or absent examples")
        self.receipt.copy_(signs)
        self.weight.zero_()
        for i in range(2):
            held = self.variant == i
            score = projection(self.gram, self.gram, self.receipt * (~held))
            self.weight.add_((vote(score) * self.receipt[:, None, :] * held).sum(-1))
        self.weight.clamp_min_(0)
        self.weight.masked_fill_((self.receipt == 0).any(-1, keepdim=True), 0)

    def read(self, cross, route, unweighted=False):
        if cross.shape != (len(route), 4, 4) or route.shape != (len(cross), 2):
            raise ValueError("Only group and language route the query")
        if (
            (route < 0).any()
            or (route[:, 0] >= 8).any()
            or (route[:, 1] >= 2).any()
            or not self.receipt.any()
        ):
            raise ValueError("Invalid route or uninitialized memory")
        slot = 2 * route[:, 0] + route[:, 1]
        read = projection(
            self.gram[slot], cross.double()[:, :, None], self.receipt[slot]
        ).squeeze(-1)
        s = vote(read)
        z = s.sum(-1)
        w = self.weight[slot]
        v = (w * s).sum(-1)
        weak = torch.where(v == 0, read.mean(-1), v / w.sum(-1).clamp_min(1))
        u = z / 4 if unweighted else torch.where(z.abs() >= 2, z / 4, weak)
        return read, u

    def forward(self, state, strength):
        if (
            state.dtype != torch.float32
            or state.shape != (len(strength), self.axis.numel())
            or strength.ndim != 1
        ):
            raise ValueError("Expected one FP32 answer state per strength")
        if not (strength.abs() <= 1).all():
            raise ValueError("Unbounded update")
        prev = state.double()
        norm = prev.norm(dim=-1, keepdim=True)
        result = (prev + 0.02 * norm * strength.double()[:, None] * self.axis).float()
        change = (result.double() - prev) / norm
        return (
            result,
            change.norm(dim=-1, keepdim=True),
            (change * self.axis).sum(-1, keepdim=True),
        )
