"""Preserve event bits and learned partitions alongside recent corrections."""

import torch
from torch import nn


class RelationHistory(nn.Module):
    def __init__(self, incidents, packed, totals, device):
        super().__init__()
        # Resolve each address's group without labels on CPU, before the first probe.
        changes = torch.as_tensor(incidents, dtype=torch.float64)
        axis = torch.linalg.svd(
            changes - changes.mean(1, keepdim=True), full_matrices=False
        )[2][0]
        partition = (axis > 0) == (axis[0] > 0)
        masks = torch.stack((torch.arange(32) < 16, partition))
        prior = torch.where(totals[0] >= totals[1], 1, -1).to(torch.int8)
        recent = torch.where(totals[1] == 0, prior, totals[1].sign()).to(torch.int8)
        for name, data in (
            ("episodes", incidents),
            ("events", packed),
            ("sums", totals),
            ("masks", masks),
            ("prior", prior),
            ("recent", recent),
        ):
            self.register_buffer(
                name, torch.as_tensor(data, device=device).contiguous().clone()
            )

    def storage(self):
        return sum(t.untyped_storage().nbytes() for t in self.buffers())

    def forward(self, probe):
        votes = probe * self.recent * (self.prior != self.recent)
        left = (self.masks * votes).sum(1, dtype=torch.int32)
        right = votes.sum(dtype=torch.int32) - left
        evidence = left.abs() + right.abs()
        prefer = evidence[1] > evidence[0]
        majority = torch.where(self.masks, left[:, None] > 0, right[:, None] > 0)
        switch = torch.where(prefer, majority[1], majority[0])
        sign = torch.where(
            probe != 0, probe, torch.where(switch, self.recent, self.prior)
        )
        return sign, prefer
