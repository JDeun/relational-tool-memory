"""Read each visible pair at the query, and carry the agreed evidence to the answer."""

import torch
from rtm_repair_reliant_layer import KernelMemory


class QueryMemory(KernelMemory):
    def retrieve(self, hidden, signs, variant, relation):
        n = len(hidden)
        if (
            hidden.shape != (n, 5, self.axis.numel())
            or signs.shape != (n, 4)
            or variant.shape != (n, 4)
            or relation.shape != (n,)
            or not ((variant == 0) | (variant == 1)).all()
            or not (signs.abs() == 1).all()
            or not (relation.abs() <= 1).all()
        ):
            raise ValueError("Expected a query marker and two signed input pairs")
        x = hidden.double()
        lengths = x.norm(dim=-1, keepdim=True)
        if not (lengths > 0).all():
            raise ValueError("Empty or invalid marker")
        x = x / lengths
        parts = []
        for i in (0, 1):
            keep = variant == i
            weights = keep * signs.double() * 0.5
            if (keep.sum(1) != 2).any() or (weights.sum(1) != 0).any():
                raise ValueError("Expected opposite labels on each pair")
            d = (x[:, :4] * weights[..., None]).sum(1)
            mid = (x[:, :4] * weights.abs()[..., None]).sum(1)
            denom = d.square().sum(1)
            proj = ((x[:, 4] - mid) * d).sum(1)
            value = torch.where(denom > 1e-12, proj / denom.clamp_min(1e-12), 0.0)
            parts.append(value.clamp(-1, 1))
        pair = torch.stack(parts, 1)
        consistent = (pair > 1e-12).all(1) | (pair < -1e-12).all(1)
        agree = torch.where(consistent, pair.mean(1), 0.0)
        return pair, agree, agree * (1 - relation.abs())

    def write(self, x, signal, scale):
        if (
            x.shape != (len(signal), self.axis.numel())
            or x.dtype != torch.float32
            or signal.ndim != 1
            or not (signal.abs() <= 1 + 1e-12).all()
            or scale not in (0.02, 0.04)
        ):
            raise ValueError("Expected bounded answer update")
        before = x.double()
        norm = before.norm(dim=-1, keepdim=True)
        if not (norm > 0).all():
            raise ValueError("Invalid state")
        after = (before + scale * norm * signal.double()[:, None] * self.axis).float()
        difference = (after.double() - before) / norm
        return after, difference.norm(dim=-1), (difference * self.axis).sum(-1)


def strengths(stage, u, agree, e):
    if stage not in range(20):
        raise ValueError("Unknown intervention")
    zero = torch.zeros_like(u)
    if stage in (0, 1):
        return zero, zero
    if stage == 2:
        return e, zero
    if stage == 3 or 11 <= stage <= 14:
        return zero, u
    if stage == 4:
        return -e, u
    if stage == 5:
        return agree, u
    if stage == 6 or 15 <= stage <= 17:
        return zero, u + e
    return e, u
