"""Paired squared-risk adjustment to an existing verification decision."""

import numpy as np
import torch
from torch import nn


def summary(x, p, delta, y, weight):
    """Weighted sufficient statistics for y - p - delta ~= delta * (x @ b)."""
    if x.ndim != 2 or any(v.shape != (len(x),) for v in (p, delta, y, weight)):
        raise ValueError("One prediction, correction, outcome and weight per row")
    if (weight < 0).any() or not all(
        np.isfinite(a).all() for a in (x, p, delta, y, weight)
    ):
        raise ValueError("Invalid risk inputs")
    design = x * delta[:, None]
    weighted = design.T * weight
    return weighted @ design, weighted @ (y - p - delta)


class PairedTrust(nn.Module):
    """The stored scale is absorbed into the coefficients at fit time."""

    def __init__(self, gram, target):
        super().__init__()
        if gram.shape != (len(target), len(target)) or target.ndim != 1:
            raise ValueError("Inconsistent normal equations")
        if not np.isfinite(gram).all() or not np.isfinite(target).all():
            raise ValueError("Nonfinite risk statistics")
        # The first column is an intercept. Penalizing by the diagonal equals
        # RMS scaling under delta squared, followed by a ridge penalty of 0.1.
        active = gram.diagonal() > 0
        b = np.zeros_like(target, dtype=np.float64)
        if active.any():
            if not active[0]:
                raise ValueError("Missing intercept")
            a = gram[np.ix_(active, active)]
            scale = np.sqrt(a.diagonal())
            system = (a / scale[:, None]) / scale[None, :]
            solution = np.linalg.solve(
                system + 0.1 * np.eye(len(a)), target[active] / scale
            )
            b[active] = solution / scale
        self.register_buffer("coefficient", torch.from_numpy(b))

    def forward(self, x, p, delta):
        if x.shape[:-1] != p.shape or p.shape != delta.shape:
            raise ValueError("Mismatched inference shapes")
        rate = (1 + x @ self.coefficient).clamp(0, 1)
        return p + rate * delta
