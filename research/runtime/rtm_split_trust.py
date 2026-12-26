"""Update trust from the age, duration sensitivity and order of a prediction."""

import torch
from torch import nn

from research.runtime.rtm_change_trust import bins


def keys(shared, fixed, pred):
    if pred.shape != (3, len(fixed)) or not ((pred >= 0) & (pred <= 1)).all():
        raise ValueError("Expected three order predictions")
    _, base = bins(shared, fixed)
    age = shared[:, 4]
    if (
        not (torch.isfinite(age) & (age >= 0) & (age == age.floor())).all()
        or not torch.isfinite(shared[:, 10]).all()
    ):
        raise ValueError("Invalid time or short-duration prediction")
    delta = fixed - shared[:, 8]
    if not ((shared[:, 8] >= 0) & (shared[:, 8] <= 1)).all():
        raise ValueError("Invalid first prediction")
    support = (pred - pred.mean(0)) * delta > 1e-12
    sensitivity = shared[:, 10].abs() > delta.abs() + 1e-12
    return (base * 8 + 4 * (age >= 8) + 2 * sensitivity)[None, :] + support


def accumulate(shared, fixed, pred, target, weights):
    if (
        target.shape != fixed.shape
        or weights.shape != pred.shape
        or not (
            ((target >= 0) & (target <= 1)).all()
            and torch.isfinite(weights).all()
            and (weights >= 0).all()
        )
    ):
        raise ValueError("Invalid training outcomes or path mass")
    idx = keys(shared, fixed, pred).flatten()
    d = pred - fixed
    return torch.stack(
        [
            torch.bincount(idx, weights=(weights * d * v).flatten(), minlength=576)
            for v in (d, target - fixed)
        ]
    )


class SplitTrust(nn.Module):
    def __init__(self, stats):
        super().__init__()
        if (
            stats.shape != (2, 576)
            or not stats.is_floating_point()
            or not torch.isfinite(stats).all()
            or (stats[0] < 0).any()
        ):
            raise ValueError("Invalid moments")
        a, b = stats
        total = a.sum()
        if total > 0:
            g = (b.sum() / total).clamp(0, 1)
            pa, pb = stats.reshape(2, 72, 8).sum(-1)
            lam = total / 72
            parent = ((pb + g * lam) / (pa + lam)).clamp(0, 1)
            rates = (
                (b + parent.repeat_interleave(8) * (lam / 8)) / (a + lam / 8)
            ).clamp(0, 1)
        else:
            parent = a.new_zeros(72)
            rates = a.new_zeros(576)
        self.register_buffer("parent", parent)
        self.register_buffer("rates", rates)

    def forward(self, shared, fixed, pred, coarse=False):
        idx = keys(shared, fixed, pred)
        rate = self.parent[idx // 8] if coarse else self.rates[idx]
        return fixed + rate * (pred - fixed)
