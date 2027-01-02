"""Signed experience and relationship writes at two earlier status tokens."""

import numpy as np
import torch
from torch import nn


class PairMemory(nn.Module):
    """Each row stores 16 old pairs, 20 new pairs and the current pair.

    State signs are in displayed order. A correction replaces an event rather
    than appending a new vote. A fixed draw keeps boundary decisions replayable.
    """

    def __init__(self, flip):
        super().__init__()
        p = torch.as_tensor(flip, dtype=torch.float64)
        if p.shape != (17, 21) or not ((p >= 0) & (p <= 1)).all() or p[:, 10].any():
            raise ValueError("Bad transfer table")
        self.register_buffer("flip", p.clone())
        self.register_buffer("events", torch.empty((0, 37, 2), dtype=torch.int8))
        self.register_buffer("strong", torch.empty(0, dtype=torch.long))
        self.register_buffer("draw", torch.empty(0, dtype=torch.float64))
        self.register_buffer("counts", torch.empty((0, 2), dtype=torch.long))

    def load(self, events, strong, draw):
        if (
            events.ndim != 3
            or events.shape[1:] != (37, 2)
            or not len(events)
            or not ((events == -1) | (events == 1)).all()
            or strong.shape != (len(events),)
            or not ((strong == 0) | (strong == 1)).all()
            or draw.shape != strong.shape
            or not ((draw >= 0) & (draw < 1)).all()
        ):
            raise ValueError("Invalid evidence")
        self.events = events.to(torch.int8).clone()
        self.strong = strong.long().clone()
        self.draw = draw.double().clone()
        self.refresh()

    def refresh(self):
        same = self.events[:, :, 0] == self.events[:, :, 1]
        self.counts = torch.stack(
            (same[:, :16].sum(-1), same[:, 16:36].sum(-1)), dim=-1
        )

    def replace(self, index, pair):
        if (
            not 0 <= index < 37
            or pair.shape != self.events[:, index].shape
            or not ((pair == -1) | (pair == 1)).all()
        ):
            raise ValueError("Invalid correction")
        self.events[:, index] = pair
        self.refresh()

    def forward(self, trust=True):
        if not len(self.events):
            raise ValueError("No receipts")
        a, b = self.counts.unbind(-1)
        y = self.events[:, -1].clone()
        if trust:
            conflict = y[:, 0] * y[:, 1] * (b - 10) < 0
            change = conflict & (self.draw < self.flip[a, b])
            idx = torch.where(change)[0]
            y[idx, 1 - self.strong[idx]] *= -1
        return y


def fit(g, target):
    if (
        g.ndim != 4
        or g.shape[:3] != (48, 2, 2)
        or not np.isfinite(g).all()
        or target.shape != (48,)
        or not np.isin(target, [0, 1]).all()
    ):
        raise ValueError("Expected two orders and two status locations")
    # Learn separately how to transmit common status and route opposite states.
    x = g.astype(float)
    y = np.stack((np.ones((48, 2)), (1 - 2 * target[:, None]) * np.array([1.0, -1.0])))
    out = []
    scales = []
    for t, sign in enumerate((1, -1)):
        z = (x[:, :, 0] + sign * x[:, :, 1]).reshape(96, -1)
        s = np.linalg.norm(z) / np.sqrt(96)
        if not s > 0:
            raise ValueError("Zero derivative")
        z /= s
        b = z.T @ np.linalg.solve(z @ z.T + np.eye(96), y[t].ravel())
        if not np.linalg.norm(b) > 1e-12:
            raise ValueError("Empty read direction")
        out.append(b)
        scales.append(s)
    return np.stack(out), np.asarray(scales)


class StatusAdapter(nn.Module):
    def __init__(self, coef, scale):
        super().__init__()
        u = torch.as_tensor(coef, dtype=torch.float64)
        if (
            u.ndim != 2
            or len(u) != 2
            or not (u.norm(dim=1) > 0).all()
            or not 0 < scale <= 1
        ):
            raise ValueError("Invalid coefficients")
        self.register_buffer("unit", (scale * u / u.norm(dim=-1, keepdim=True)).float())

    def forward(self, signs):
        if (
            signs.ndim != 2
            or signs.shape[1] != 2
            or not ((signs == -1) | (signs == 1)).all()
        ):
            raise ValueError("Expected two signs")
        u, v = signs.float().unbind(-1)
        common = (u + v)[:, None] * self.unit[0] / 2
        diff = (u - v)[:, None] * self.unit[1] / 2
        return torch.stack([common + diff, common - diff], 1)
