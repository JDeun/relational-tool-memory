"""Learn distinct gains for common observations and order-specific corrections."""

import torch
from torch import nn


def moments(k, p, fixed, d, y, w):
    if not (
        p.shape == d.shape == w.shape == (3, len(k))
        and fixed.shape == y.shape == k.shape
        and ((k >= 0) & (k < 288)).all()
        and torch.isfinite(w).all()
        and (w >= 0).all()
        and torch.isfinite(d).all()
        and all(((x >= 0) & (x <= 1)).all() for x in (p, fixed, y))
    ):
        raise ValueError("Invalid past observations")
    u = fixed - p
    v = y - p
    terms = (u * u, u * d, d * d, u * v, d * v)
    return torch.stack(
        [torch.bincount(k, weights=(w * x).sum(0), minlength=288) for x in terms]
    )


def minimize(stats):
    if (
        stats.shape != (5, 288)
        or not torch.isfinite(stats).all()
        or not stats.is_floating_point()
    ):
        raise ValueError("Invalid cell moments")
    a, b, c, g, h = stats
    if (
        (a < 0).any()
        or (c < 0).any()
        or (b.abs() > a.sqrt() * c.sqrt() * (1 + 1e-10)).any()
    ):
        raise ValueError("Indefinite quadratic")
    a = a + a.mean()
    c = c + c.mean()
    if not a.sum():
        if g.any():
            raise ValueError("Inactive common axis")
        a = torch.ones_like(a)
    if not c.sum():
        if h.any():
            raise ValueError("Inactive order axis")
        c = torch.ones_like(c)
    det = a * c - b * b
    if not (det > 0).all():
        raise ValueError("Ill-conditioned regularized objective")
    xs = [((g * c - b * h) / det).clamp(0, 1)]
    ys = [((a * h - b * g) / det).clamp(0, 4)]
    for x in (torch.zeros_like(a), torch.ones_like(a)):
        xs.append(x)
        ys.append(((h - b * x) / c).clamp(0, 4))
    for y in (torch.zeros_like(a), torch.full_like(a, 4)):
        xs.append(((g - b * y) / a).clamp(0, 1))
        ys.append(y)
    x, y = torch.stack(xs), torch.stack(ys)
    loss = x * (a * x - 2 * g) + y * (c * y - 2 * h) + 2 * b * x * y
    best = loss.argmin(0, keepdim=True)
    return torch.cat([v.gather(0, best) for v in (x, y)]), xs[3]


class TwoGain(nn.Module):
    def __init__(self, stats):
        super().__init__()
        table, common = minimize(stats)
        self.register_buffer("table", table)
        self.register_buffer("common", common)

    def forward(self, k, p, fixed, d, refit=False):
        if (
            p.shape != d.shape
            or p.shape != (3, len(k))
            or fixed.shape != k.shape
            or not ((k >= 0) & (k < 288)).all()
        ):
            raise ValueError("Unaligned forecasts")
        a, b = self.table[:, k]
        if refit:
            a, b = self.common[k], 0
        return (p + a * (fixed - p) + b * d).clamp(0, 1)
