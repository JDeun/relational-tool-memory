"""Archive-based shrinkage for mixtures of a fixed and a risk-aware verification."""

import numpy as np
import torch
from torch import nn


def evidence(shared, fixed):
    """Only use a check after it arrives, with the current phase and current probability."""
    if shared.shape != (len(fixed), 43) or fixed.ndim != 1:
        raise ValueError("One shared observation per response")
    phase = shared[:, 1:4]
    hit = shared[:, 5]
    if (
        not ((phase == 0) | (phase == 1)).all()
        or not (phase.sum(1) == 1).all()
        or not ((hit == 0) | (hit == 1)).all()
    ):
        raise ValueError("Invalid phase or response")
    if not np.isfinite(shared).all() or not np.isfinite(fixed).all():
        raise ValueError("Non-finite observation")
    agreement = (fixed - shared[:, 8]) * shared[:, 10] > 0
    return (
        8 * phase.argmax(1) + 4 * hit.astype(int) + 2 * (shared[:, 7] > 0.5) + agreement
    )


def moments(keys, direct, fixed, labels, weights):
    if any(
        v.shape != (len(keys),) or not np.isfinite(v).all()
        for v in (keys, direct, fixed, labels, weights)
    ):
        raise ValueError("Invalid sample")
    if (weights < 0).any() or (keys < 0).any() or (keys >= 24).any():
        raise ValueError("Invalid weight or bin")
    d = direct - fixed
    return np.stack(
        [np.bincount(keys, weights * d * x, minlength=24) for x in (d, labels - fixed)]
    )


class AgreementTransfer(nn.Module):
    def __init__(self, stats):
        super().__init__()
        if (
            stats.shape != (2, 24)
            or not np.isfinite(stats).all()
            or (stats[0] < 0).any()
        ):
            raise ValueError("Invalid archive")
        a, b = stats
        total = a.sum()
        g = np.clip(b.sum() / total, 0, 1) if total else 0.0
        prior = total / 24
        rates = np.clip((b + prior * g) / (a + prior), 0, 1) if total else np.zeros(24)
        self.register_buffer("rates", torch.as_tensor(rates, dtype=torch.float64))
        self.register_buffer("pooled", torch.tensor(g, dtype=torch.float64))

    def forward(self, keys, fixed, pred):
        return fixed + self.rates[keys] * (pred - fixed)
