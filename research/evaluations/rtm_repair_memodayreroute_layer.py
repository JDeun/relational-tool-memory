"""Restricted, question-blind rerouting. A slot holds two past experiences."""

import torch
from torch import nn
from torch.nn.functional import normalize


class Bank(nn.Module):
    def __init__(self, pairs, refs, origin):
        super().__init__()
        if (
            pairs.shape != (64, 2, 1024)
            or refs.shape != (64, 2)
            or origin.shape != (2, 1024)
        ):
            raise ValueError("Expected 64 bilingual experience pairs")
        for item in (pairs, refs, origin):
            if not torch.isfinite(item).all():
                raise ValueError("Non-finite memory")
        c = pairs.mean(1) - origin[torch.arange(64) % 2]
        for k, v in {
            "origin": origin,
            "unit": normalize(c),
            "valid": refs[:, 0] > refs[:, 1],
            "delta": -0.5 * c,
        }.items():
            self.register_buffer(k, v)

    def route(self, x, index, pool):
        # The designated record and the set of available records are the only keys.
        if pool.ndim != 2 or pool.shape[0] != len(x) or index.shape != (len(x),):
            raise ValueError("Missing address or search pool")
        q = normalize(x - self.origin[index % 2])
        sim = (q * self.unit[index]).sum(-1)
        initial = torch.where(self.valid[index] & (sim >= 0.15), index, -1)
        rejected = torch.where(initial < 0)[0]
        chosen = initial.clone()
        if len(rejected):
            candidates = pool[rejected]
            scores = (q[rejected, None] * self.unit[candidates]).sum(-1)
            best, bestj = scores.masked_fill(~self.valid[candidates], -torch.inf).max(
                -1
            )
            take = (best >= 0.15) & (best - sim[rejected] >= 0.10)
            top = candidates.gather(1, bestj[:, None]).flatten()
            chosen[rejected] = torch.where(take, top, -1)
        return initial, chosen

    def edit(self, x, w):
        return torch.where(w[:, None] >= 0, x + self.delta[w.clamp_min(0)], x)

    def forward(self, x, i):
        ids = torch.tensor([i])
        pool = (torch.arange(32) * 2 + i % 2)[None]
        _, w = self.route(x[None], ids, pool)
        return self.edit(x[None], w)[0]
