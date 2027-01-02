"""Estimate trust by protecting the least well served historical group."""

import numpy as np
import torch
from torch import nn

from research.runtime.rtm_change_trust import bins


def indices(shared, fixed):
    _, base = bins(shared, fixed)
    age = shared[:, 4]
    if (
        not (torch.isfinite(age) & (age >= 0) & (age == age.floor())).all()
        or not torch.isfinite(shared[:, 10]).all()
    ):
        raise ValueError("Invalid observation")
    sensitive = shared[:, 10].abs() > (fixed - shared[:, 8]).abs() + 1e-12
    return base * 4 + 2 * (age >= 8) + sensitive


def solve(c, a, b, parent, penalty):
    """Bound max_t min_group c + 2 b t - a t² - penalty ||t-parent||²."""
    if (
        c.ndim != 1
        or parent.ndim != 1
        or not c.size
        or not parent.size
        or a.shape != b.shape
        or a.shape != (c.size, parent.size)
    ):
        raise ValueError("Invalid group layout")
    if (
        not all(np.isfinite(z).all() for z in (c, a, b, parent))
        or (a < 0).any()
        or not ((parent >= 0) & (parent <= 1)).all()
        or not (0 < penalty < float("inf"))
    ):
        raise ValueError("Invalid group moments")

    def values(t):
        return c + 2 * (b @ t) - a @ (t * t) - penalty * ((t - parent) ** 2).sum()

    def maximize(x, y):
        return np.clip((y + penalty * parent) / (x + penalty), 0, 1)

    w = np.full(len(c), 1 / len(c))
    best = parent.copy()
    lower = float(values(best).min())
    upper = np.inf
    mean = np.zeros_like(parent, dtype=float)
    for step in range(512):
        x, y = w @ a, w @ b
        t = maximize(x, y)
        gain = values(t)
        bound = float(w @ gain)
        if bound < upper:
            upper = bound
            dual = w.copy()
        mean += (t - mean) / (step + 1)
        for v, score in ((t, gain), (mean, values(mean))):
            if score.min() > lower:
                best = v.copy()
                lower = float(score.min())
        k = gain.argmin()
        dx, dy = a[k] - x, b[k] - y
        lo, hi = 0.0, 1.0
        for _ in range(20):
            mid = (lo + hi) / 2
            v = maximize(x + mid * dx, y + mid * dy)
            slope = c[k] - w @ c + 2 * (dy @ v) - dx @ (v * v)
            if slope < 0:
                lo = mid
            else:
                hi = mid
        alpha = (lo + hi) / 2
        w *= 1 - alpha
        w[k] += alpha
        w /= w.sum()
    if lower > upper + 1e-12:
        raise ArithmeticError("Inconsistent primal and dual bounds")
    return best, dual, lower, upper


class GroupTrust(nn.Module):
    def __init__(self, rates, average):
        super().__init__()
        for k, v in (("rates", rates), ("average", average)):
            if v.shape != (288,) or not ((v >= 0) & (v <= 1)).all():
                raise ValueError("Invalid trust table")
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float64))

    def forward(self, shared, fixed, pred, coarse=False):
        if pred.shape != (3, len(fixed)) or not ((pred >= 0) & (pred <= 1)).all():
            raise ValueError("Invalid order forecasts")
        idx = indices(shared, fixed)
        table = self.average if coarse else self.rates
        return fixed + table[idx] * (pred - fixed)
