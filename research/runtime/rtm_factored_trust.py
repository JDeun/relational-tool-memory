"""Learn trust in general evidence, a duration revision, a verification and cause order."""

from itertools import product

import numpy as np
import torch
from torch import nn

MODES = ("full", "tied", "noDuration", "noInteraction", "noOrder", "previous")
CAP = np.array([1.0, 1.0, 1.0, 4.0])


def terms(k, p, fixed, period, interaction, order, y, w):
    if not (
        p.shape == order.shape == w.shape == (3, len(k))
        and k.shape == fixed.shape == period.shape == interaction.shape == y.shape
        and k.dtype == torch.int64
        and ((k >= 0) & (k < 288)).all()
        and (w >= 0).all()
        and all(
            torch.isfinite(v).all()
            for v in (p, fixed, period, interaction, order, y, w)
        )
    ):
        raise ValueError("Invalid observation block")
    design = (fixed - p, period.expand_as(p), interaction.expand_as(p), order, y - p)
    out = torch.empty((288, 5, 5), dtype=torch.float64)
    for i, a in enumerate(design):
        for j in range(i + 1):
            out[:, i, j] = out[:, j, i] = torch.bincount(
                k, weights=(w * a * design[j]).sum(0), minlength=288
            )
    return out


def reduce_axes(mode):
    if mode not in MODES:
        raise ValueError("Unknown restriction")
    axes = {
        "full": [0, 1, 2, 3],
        "tied": [0, 1, 3],
        "noDuration": [0, 2, 3],
        "noInteraction": [0, 1, 3],
        "noOrder": [0, 1, 2],
        "previous": [0, 3],
    }[mode]
    matrix = np.eye(4)[:, axes]
    if mode == "tied":
        matrix[2, 1] = 1.0
    return matrix, CAP[axes]


def solve(stats, mode):
    if (
        stats.shape != (288, 5, 5)
        or not np.isfinite(stats).all()
        or not np.array_equal(stats, stats.transpose(0, 2, 1))
    ):
        raise ValueError("Invalid sufficient statistics")
    if np.linalg.eigvalsh(stats).min() < -1e-10:
        raise ValueError("Indefinite second moments")
    design, cap = reduce_axes(mode)
    full = stats[:, :4, :4].copy()
    penalty = full.diagonal(axis1=1, axis2=2).mean(0)
    # Preserve the sum of the original penalties when tying two axes.
    full += np.diag(penalty)
    gram = design.T @ full @ design
    rhs = stats[:, :4, 4] @ design
    inactive = (gram.diagonal(axis1=1, axis2=2) == 0).all(0)
    if inactive.any():
        if rhs[:, inactive].any():
            raise ValueError("Invalid inactive axis")
        gram += np.diag(inactive.astype(float))
    best = np.full(len(stats), np.inf)
    table = np.zeros_like(rhs)
    for state in product((0, 1, 2), repeat=len(cap)):
        # An optimum lies on a face or is stationary in its interior.
        free = np.array(state) == 2
        x = np.zeros_like(rhs)
        x[:, np.array(state) == 1] = cap[np.array(state) == 1]
        if free.any():
            reduced = gram[:, free][:, :, free]
            b = rhs[:, free] - (gram[:, free] @ x[:, :, None])[..., 0]
            x[:, free] = np.linalg.solve(reduced, b[:, :, None])[..., 0]
        loss = (((gram @ x[:, :, None])[..., 0] - 2 * rhs) * x).sum(1)
        better = (loss < best) & ((x >= 0) & (x <= cap)).all(1)
        table[better] = x[better]
        best[better] = loss[better]
    grad = (gram @ table[:, :, None])[..., 0] - rhs
    error = float(abs(table - np.clip(table - grad, 0, cap)).max())
    assert error <= 1e-10 and np.isfinite(best).all(), error
    return table @ design.T, float((best + stats[:, 4, 4]).sum()), error


class FactoredTrust(nn.Module):
    def __init__(self, table):
        super().__init__()
        if table.shape != (288, 4) or not ((table >= 0) & (table <= CAP)).all():
            raise ValueError("Invalid four-axis coefficients")
        self.register_buffer("table", torch.as_tensor(table, dtype=torch.float64))

    def forward(self, k, p, fixed, period, interaction, order):
        if not (
            p.shape == order.shape == (3, len(k))
            and k.shape == fixed.shape == period.shape == interaction.shape
            and k.dtype == torch.int64
            and ((k >= 0) & (k < 288)).all()
        ):
            raise ValueError("Misaligned trust inputs")
        h, a, b, t = self.table[k].T
        return (p + h * (fixed - p) + a * period + b * interaction + t * order).clamp(
            0, 1
        )
