"""R7772/73. Preserve episodic edits, add a learned signed relation to the writer."""

import numpy as np
import rtm_repair_memoselective_layer as base
import torch
from rtm_repair_memofactor_run import read as original_read
from torch import nn

MODES, restore, measure = base.MODES, base.restore, base.measure


def read(slots, query, rows):
    if slots.shape[-1] != query.shape[-1] + 10:
        raise ValueError("Missing old-to-query relation features")
    x, y = original_read(slots[..., :-10], query, rows)
    sign = 1 - 2 * rows[:, 2:4]
    extra = slots[rows[:, 0], :, -10:] * sign[..., None]
    return np.concatenate([x, extra], -1), y


class Signed(nn.Module):
    def __init__(self, net, coef):
        super().__init__()
        if coef.shape != (10,) or not torch.isfinite(coef).all():
            raise ValueError("Need ten training coefficients")
        self.net = net
        self.register_buffer("coef", coef)

    def parts(self, x):
        y = x[..., -10:] * self.coef
        return torch.stack([y[..., :6].sum(-1), y[..., 6:].sum(-1)], -1)

    def forward(self, h, x, orientation, mode=0):
        a, _, e = self.net(h, x[..., :-10], orientation)
        signs = self.parts(x)
        score = (
            signs.sum(-1),
            torch.zeros_like(signs[..., 0]),
            signs[..., 0],
            signs[..., 1],
        )[mode]
        z = e[..., 3:] + 0.08 * score.clamp(-1, 1)[..., None]
        pair = (0.5 * torch.tanh(16 * z)) @ self.net.direction[3:]
        b = torch.stack([pair[:, 0], pair[:, 1] * orientation[:, None]], 1)
        return a, b, torch.cat([e[..., :3], z], -1)


def paths(tail, rec, nets, x, orientation):
    primary = base.paths(tail, rec, nets, x, orientation)
    logits = []
    signals = []
    for mode in (1, 2, 3):
        _, b, e = nets[0](rec["h"], x, orientation, mode)
        logits.append(base.project(tail, rec, "internal", base.shifts(b)[:4]))
        signals.append(e[..., 3:])
    return (*primary, torch.stack(logits), torch.stack(signals), nets[0].parts(x))
