"""Predict the value of a check using only information at the decision point."""

import torch
from torch import nn

FEATURES = ("D", "H", "M", "U", "S", "HD", "HM", "HU", "HS")


def inputs(long, short, remaining):
    if not (
        long.shape == short.shape == remaining.shape
        and ((long >= 0) & (long <= 1) & (short >= 0) & (short <= 1)).all()
        and (
            (remaining >= 1) & (remaining <= 64) & (remaining == remaining.floor())
        ).all()
    ):
        raise ValueError("Invalid pre-check information")
    s = short - long
    d = s.abs()
    m = (short + long) * 0.5
    u = m * (1 - m)
    h = remaining
    return torch.stack([d, h, m, u, s, h * d, h * m, h * u, h * s], -1)


class CheckValue(nn.Module):
    """One fixed coefficient vector per allocation policy."""

    def __init__(self, coefficients):
        super().__init__()
        w = torch.as_tensor(coefficients, dtype=torch.float64).detach().clone()
        if w.ndim != 2 or w.shape[1] != len(FEATURES) or not torch.isfinite(w).all():
            raise ValueError("Expected finite rows of nine coefficients")
        self.register_buffer("weights", w)

    def forward(self, long, short, remaining):
        x = inputs(long.double(), short.double(), remaining.double())
        return torch.nn.functional.linear(x, self.weights)
