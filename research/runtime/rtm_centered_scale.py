"""Scale a centered, order-specific correction independently of a common forecast."""

import torch
from torch import nn

from research.runtime.rtm_group_trust import indices


def bins(shared, fixed):
    return 4 * shared[:, 1:4].argmax(1) + indices(shared, fixed) % 4


def center(base, changed):
    if (
        base.shape != changed.shape
        or base.ndim != 2
        or base.shape[0] != 3
        or not all(((z >= 0) & (z <= 1)).all() for z in (base, changed))
    ):
        raise ValueError("Expected three bounded order forecasts")
    d = changed - base
    return ((d - d.roll(1, 0)) + (d - d.roll(-1, 0))) / 3


def moments(k, p, d, y, w):
    if (
        p.shape != d.shape
        or p.shape != w.shape
        or p.shape != (3, len(k))
        or k.shape != y.shape
        or not (
            ((k >= 0) & (k < 12)).all()
            and torch.isfinite(w).all()
            and (w >= 0).all()
            and ((y >= 0) & (y <= 1)).all()
            and ((p >= 0) & (p <= 1)).all()
            and torch.isfinite(d).all()
        )
    ):
        raise ValueError("Invalid training sample")
    return torch.stack(
        [
            torch.bincount(k, weights=(w * d * v).sum(0), minlength=12)
            for v in (d, y - p)
        ]
    )


class CenteredScale(nn.Module):
    def __init__(self, stats):
        super().__init__()
        if (
            stats.shape != (2, 12)
            or not torch.isfinite(stats).all()
            or (stats[0] < 0).any()
        ):
            raise ValueError("Invalid correction moments")
        a, b = stats
        total = a.sum()
        if total > 0:
            prior = (b.sum() / total).clamp(0, 4)
            lam = total / 12
            values = ((b + lam * prior) / (a + lam)).clamp(0, 4)
        else:
            values = torch.zeros_like(a)
        self.register_buffer("rates", values)

    def forward(self, k, p, d):
        if (
            p.shape != d.shape
            or p.shape != (3, len(k))
            or not (
                ((k >= 0) & (k < 12)).all()
                and ((p >= 0) & (p <= 1)).all()
                and torch.isfinite(d).all()
            )
        ):
            raise ValueError("Invalid correction")
        return (p + self.rates[k] * d).clamp(0, 1)
