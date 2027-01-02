"""Separate the episode residual from the role shared across the four examples."""

import torch
from rtm_repair_tagbank_layer import TagBank

# Index of the original write with identical receipts and the same late read.
REFERENCE = (5, 6, 7, 8, 9, 10, 13, 14, 6, 7, 8, 9, 10, 13, 14, 11, 5, 5, 5, 5, 5)


class ResidualBank(TagBank):
    def forward(self, hidden, episodes, signs, mode):
        if isinstance(mode, str):
            return super().forward(hidden, episodes, signs, mode)
        stage, score = mode
        if (
            not (19 <= stage < 40)
            or score.shape != (len(hidden),)
            or hidden.shape[:2] != episodes.shape
            or signs.shape != episodes.shape
            or hidden.dtype != torch.float32
        ):
            raise ValueError("Unexpected episode write")
        before = hidden.double()
        tag = torch.where(signs < 0, 2, signs.long())
        z = self.individual[episodes, tag]
        if stage != 37:
            z = z - self.relation[episodes // 4, tag]
        n = before.norm(dim=-1)
        factor = (0.1 * n / z.norm(dim=-1).clamp_min(1e-12)).clamp_max(1.0)
        if stage != 38:
            factor = factor * (1 - score.double().abs())[:, None]
        edited = (before + factor[..., None] * z).float()
        diff = edited.double() - before
        return (
            edited,
            diff.norm(dim=-1) / n,
            (diff * self.contrast[episodes]).sum(-1) / n.square(),
        )
