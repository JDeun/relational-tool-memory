"""Use a separate two-dimensional subspace for request evidence."""

import numpy as np
import torch
from rtm_repair_canary_layer import Evidence

SEED = 698807
MODES = ("split", "shared", "status", "blank", "signal")


def split_axes(axes):
    """Draw both directions once on CPU, independently of any requests."""
    a = axes.detach().cpu().double().numpy()
    if (
        a.ndim != 2
        or a.shape[0] != 2
        or a.shape[1] < 4
        or not np.allclose(a @ a.T, np.eye(2), atol=1e-6, rtol=0)
    ):
        raise ValueError("Need two orthonormal status axes and two free dimensions")
    x = np.random.default_rng(SEED).standard_normal(a.shape)
    x -= (x @ a.T) @ a
    for j in range(2):
        if j:
            x[1] -= (x[1] @ x[0]) * x[0]
        norm = np.linalg.norm(x[j])
        if not np.isfinite(norm) or norm < 1e-10:
            raise ValueError("Degenerate evidence direction")
        x[j] /= norm
    return torch.as_tensor(x, dtype=torch.float32, device=axes.device)


class GlassMemory(Evidence):
    def __init__(self, unit, *, split):
        super().__init__(unit)
        self.split = split
        if split:
            self.axes = split_axes(self.axes)

    def forward(self, idx, adapter, mode):
        if mode not in MODES or self.split != (mode != "shared"):
            raise ValueError("Incorrect basis for write mode")
        _, delta = super().forward(idx, adapter)
        if mode in ("signal", "blank"):
            delta[:, :2].zero_()
        if mode in ("status", "blank"):
            delta[:, 2].zero_()
        return delta

    def bounds(self, mode, adapter):
        status = 0.0 if mode in ("signal", "blank") else adapter.unit[1].norm().item()
        request = 0.0 if mode in ("status", "blank") else 0.08
        return status, request
