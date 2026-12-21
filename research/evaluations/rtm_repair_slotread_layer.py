"""Single-display binary head and in-place ledger correction protocol."""

import numpy as np
import torch
from rtm_repair_dispatch_layer import PairMemory
from torch import nn


def fit(hidden, train):
    """Rows are ticket, order, conflict sign of displayed first tool, width."""
    if (
        hidden.shape[:3] != (48, 2, 2)
        or hidden.ndim != 4
        or train.shape != (48,)
        or not np.isin(train, [0, 1]).all()
    ):
        raise ValueError("Unexpected train displays")
    h = hidden.reshape(192, -1).astype(float)
    center = h.mean(0)
    scale = np.linalg.norm(h - center) / np.sqrt(len(h))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate training features")
    d = np.tile([-1.0, 1.0], 96)[:, None]
    x = (h - center) / scale
    z = np.column_stack([x, d * x, d])
    want = (1.0 - 2.0 * train[:, None]) * np.array([1.0, -1.0])
    y = d[:, 0] * np.repeat(want.ravel(), 2)
    w = z.T @ np.linalg.solve(z @ z.T + 0.1 * np.eye(len(z)), y)
    return center, np.asarray(scale), w


class Readout(nn.Module):
    def __init__(self, center, scale, w):
        super().__init__()
        if w.shape != (2 * len(center) + 1,) or not scale > 0:
            raise ValueError("Inconsistent model width")
        for k, v in (("center", center), ("scale", scale), ("weight", w)):
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float64).clone())

    def forward(self, hidden, signs):
        if (
            hidden.ndim != 2
            or hidden.shape[-1] != len(self.center)
            or signs.shape != (len(hidden), 2)
        ):
            raise ValueError("Expected one state pair per request")
        a, b = signs.double().unbind(1)
        x = (hidden.double() - self.center) / self.scale
        z = torch.cat([x, x * a[:, None], a[:, None]], dim=1)
        return torch.where(a == b, a, z @ self.weight)


def exercise(flip):
    """48 actual ledgers. Six allow transfer and the rest see no new majority."""
    i = torch.arange(48)
    strong = (i + i // 8) % 2
    signs = torch.ones((48, 37, 2), dtype=torch.int8)
    signs[:, :8, 1] = -1
    signs[i % 8 != 0, 16:26, 1] = -1
    signs[:, -1, 1] = -1
    signs[i % 4 >= 2, -1] *= -1
    m = PairMemory(flip)
    m.load(signs, strong, torch.full((48,), 0.5, dtype=torch.float64))
    if int((m() != m(False)).sum()) != 6:
        raise ValueError("Unrepresentative history")
    wrong = signs[:, -1].clone()
    wrong[i, 1 - strong] *= -1
    return m, signs[:, -1].clone(), wrong
