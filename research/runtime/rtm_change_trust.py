"""Share the reliability adjustment across internal and direct order forecasts."""

import torch
from torch import nn

from research.runtime.rtm_order_trust import context


def bins(shared, fixed):
    base, _ = context(shared)
    if fixed.shape != base.shape or not ((fixed >= 0) & (fixed <= 1)).all():
        raise ValueError("Invalid reference forecast")
    agreement = (fixed - shared[:, 8]) * shared[:, 10] > 0
    original = base + agreement
    shift = shared[:, 7] - shared[:, 6]
    change = (shift > 1e-12).long() - (shift < -1e-12).long()
    return original, 3 * original + 1 + change


def moments(idx, count, z, fixed, y, w):
    if (
        count not in (24, 72)
        or idx.shape != fixed.shape
        or fixed.shape != y.shape
        or z.shape != w.shape
        or z.shape != (3, len(idx))
    ):
        raise ValueError("Unaligned order probabilities")
    if (
        not ((idx >= 0) & (idx < count)).all()
        or not (w >= 0).all()
        or not torch.isfinite(w).all()
    ):
        raise ValueError("Invalid context or path weight")
    if not all(((v >= 0) & (v <= 1)).all() for v in (z, fixed, y)):
        raise ValueError("Invalid forecast or outcome")
    d = z - fixed
    return torch.stack(
        [
            torch.bincount(idx, weights=(w * d * value).sum(0), minlength=count)
            for value in (d, y - fixed)
        ]
    )


class ChangeTrust(nn.Module):
    def __init__(self, stats):
        super().__init__()
        if (
            stats.shape not in ((2, 24), (2, 72))
            or not torch.isfinite(stats).all()
            or (stats[0] < 0).any()
        ):
            raise ValueError("Invalid prior moments")
        a, b = stats
        total = a.sum()
        if total > 0:
            g = (b.sum() / total).clamp(0, 1)
            penalty = total / len(a)
            rates = ((b + penalty * g) / (a + penalty)).clamp(0, 1)
        else:
            rates = torch.zeros_like(a)
        self.register_buffer("rates", rates)

    def forward(self, key, fixed, z):
        if (
            key.shape != fixed.shape
            or z.shape != (3, len(key))
            or not ((key >= 0) & (key < len(self.rates))).all()
        ):
            raise ValueError("Unaligned input")
        return fixed + self.rates[key] * (z - fixed)
