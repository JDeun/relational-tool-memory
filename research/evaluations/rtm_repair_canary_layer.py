"""Live receipt replacement and a signed write into the request residual."""

from itertools import product

import numpy as np
import torch
from torch import nn

KEY = np.array(list(product((-1, 1), repeat=3)), dtype=np.int8)


def rows(n, receipts=None):
    # Flatten ticket, display order, displayed first sign d, observed A
    # sign u, intervention outcome z. Receipts depend on canonical A role.
    x = np.tile(KEY, (n * 2, 1))
    if receipts is not None:
        i = np.arange(len(x))
        s = (i // 8 % 2) ^ (x[:, 0] != x[:, 1]).astype(int)
        x[:, 2] = receipts[i // 16, s, i % 2]
    return x


class Evidence(nn.Module):
    def __init__(self, unit):
        super().__init__()
        x = torch.as_tensor(unit, dtype=torch.float64)
        a = x[0] / x[0].norm()
        b = x[1] - a * (a @ x[1])
        if not b.norm() > 1e-10:
            raise ValueError("Degenerate directions")
        self.register_buffer("axes", torch.stack([a, b / b.norm()]).float())
        self.register_buffer("record", torch.empty((0, 3), dtype=torch.int8))

    def load(self, key):
        key = torch.as_tensor(key, dtype=torch.int8, device=self.axes.device)
        if key.ndim != 2 or key.shape[1] != 3 or not ((key == 1) | (key == -1)).all():
            raise ValueError("Bad paired receipt")
        self.record = key.clone()

    def replace(self, new_sign):
        z = torch.as_tensor(new_sign, dtype=torch.int8, device=self.axes.device)
        if z.shape != self.record[:, 2].shape or not ((z == 1) | (z == -1)).all():
            raise ValueError("Bad edit")
        self.record[:, 2] = z

    def forward(self, idx, adapter):
        d, u, z = self.record[idx].unbind(1)
        signs = torch.stack([d, -d], 1)
        first = adapter(signs)
        code = torch.stack([u, u * z], 1).float()
        third = (code @ self.axes) * (0.08 / np.sqrt(2))
        return signs, torch.cat((first, third[:, None, :]), dim=1)


def labels(target, conditional):
    if (
        target.shape != (48,)
        or not np.isin(target, [0, 1]).all()
        or conditional.shape != (2, 2)
    ):
        raise ValueError("Expected training sides and receipt-conditioned means")
    d, u, z = rows(len(target)).T
    order = np.arange(len(d)) // 8 % 2
    first_side = np.repeat(target, 16) ^ order
    weak = (first_side != (d != u)).astype(int)
    return u * conditional[(z > 0).astype(int), weak]


def matrix(h, params, explicit):
    center, scale = params
    x = (h.astype(float) - center) / scale
    d, u, z = rows(len(x) // 16).T
    base = np.column_stack([x, x * d[:, None], d])
    return np.column_stack([base, u, u * z]) if explicit else base


def fit(h, target, conditional, explicit=False):
    if h.ndim != 2 or len(h) != 768:
        raise ValueError("Expected 768 rows")
    center = h.astype(float).mean(0)
    scale = np.linalg.norm(h - center) / np.sqrt(len(h))
    if not scale > 0 or not np.isfinite(scale):
        raise ValueError("Bad scale")
    x = matrix(h, (center, scale), explicit)
    y = labels(target, conditional)
    coef = x.T @ np.linalg.solve(x @ x.T + 0.1 * np.eye(len(y)), y)
    return center, np.asarray(scale), coef


def apply(h, params, explicit=False):
    return matrix(h, params[:2], explicit) @ params[2]


def expand(x):
    # Existing signed panel has two d values per display. The direct
    # control has one state per display. Neither has seen the receipt.
    repeats = {3: 8, 4: 4}[x.ndim]
    return np.repeat(x.reshape(-1, x.shape[-1]), repeats, axis=0)
