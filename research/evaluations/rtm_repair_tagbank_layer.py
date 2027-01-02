"""Episode-specific hidden role vectors at the positions of four prior examples."""

import numpy as np
import torch
from rtm_repair_tagbank_data import STATES
from torch import nn


def labels(stage, route, order, receipt, variant):
    if (
        stage not in range(16)
        or route.shape != (len(order), 2)
        or order.shape[1:] != (4,)
    ):
        raise ValueError("Only visible routing and four episodes")
    first = 4 * (2 * route[:, 0] + route[:, 1])
    if not np.array_equal(np.sort(order, axis=1), first[:, None] + np.arange(4)):
        raise ValueError("Unrelated history")
    if stage == 0:
        return np.zeros((len(order), 2, 4), np.int8)
    state = np.zeros(len(order), int)
    if 1 <= stage <= 6:
        state[:] = stage - 1
    if 8 <= stage <= 13:
        state[:] = stage - 8
    if stage == 14:
        state[route[:, 0] == 2] = 1
    sign = receipt[order] * STATES[state[:, None], variant[order]]
    return np.stack([sign, -sign], axis=1)


class TagBank(nn.Module):
    def __init__(self, bank):
        super().__init__()
        if (
            bank.ndim != 3
            or bank.shape[:2] != (64, 3)
            or not torch.isfinite(bank).all()
        ):
            raise ValueError("Incomplete memory")
        z = bank.detach().double()
        offsets = z - z[:, 0:1]
        self.register_buffer("individual", offsets)
        self.register_buffer("relation", offsets.reshape(16, 4, 3, -1).mean(1))
        self.register_buffer("contrast", z[:, 1] - z[:, 2])

    def forward(self, hidden, episodes, signs, mode):
        if (
            mode not in ("shared", "contextual", "off")
            or hidden.shape[:2] != episodes.shape
            or signs.shape != episodes.shape
        ):
            raise ValueError("Unexpected dimensions or write mode")
        if hidden.dtype != torch.float32 or not ((signs >= -1) & (signs <= 1)).all():
            raise ValueError("Expected single-precision states and valid signs")
        tag = torch.where(signs < 0, 2, signs.long())
        before = hidden.double()
        if mode == "off":
            edited = hidden
        else:
            update = (
                self.relation[episodes // 4, tag]
                if mode == "shared"
                else self.individual[episodes, tag]
            )
            edited = (before + update).float()
        diff = edited.double() - before
        n = before.norm(dim=-1)
        delta = diff.norm(dim=-1) / n
        dot = (diff * self.contrast[episodes]).sum(-1) / n.square()
        return edited, delta, dot
