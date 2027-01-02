"""R7754/55. Apply query-dependent gains after the fixed metric pools its features."""

import rtm_repair_memoselective_layer as base
import torch
from torch import nn

MODES, restore, measure = base.MODES, base.restore, base.measure


class Residual(nn.Module):
    def __init__(self, net, center, coef):
        super().__init__()
        if (
            center.ndim != 1
            or coef.shape != (len(center), 3)
            or not all(torch.isfinite(t).all() for t in (center, coef))
        ):
            raise ValueError("Malformed question residual")
        self.net = net
        self.register_buffer("center", center)
        self.register_buffer("coef", coef)

    def gain(self, h):
        u = nn.functional.normalize(h, dim=-1)
        return 1 + 0.5 * torch.tanh(4 * ((u - self.center) @ self.coef))

    def forward(self, h, x, orientation, scale=None):
        a, _, e = self.net(h, x, orientation)
        scale = self.gain(h) if scale is None else scale
        if scale.shape != (len(h), 3):
            raise ValueError("Three channel gains per display required")
        z = e[..., 3:] * scale[:, None]
        pair = (0.5 * torch.tanh(16 * z)) @ self.net.direction[3:]
        b = torch.stack([pair[:, 0], pair[:, 1] * orientation[:, None]], 1)
        return a, b, torch.cat([e[..., :3], z], -1)


def sources(gain):
    if gain.shape != (1024, 3):
        raise ValueError("Missing paired displays")
    within = gain.view(2, 512, 3).roll(64, 1).reshape_as(gain)
    return torch.ones_like(gain), gain.roll(512, 0), within


def differences(gain, controls):
    delta = abs(gain[None] - torch.stack(controls))
    return torch.stack([delta.mean(2), delta.amax(2)], 2)


def paths(tail, rec, nets, controls, x, orientation):
    primary = base.paths(tail, rec, nets, x, orientation)
    logits = []
    signals = []
    for scale in controls:
        _, b, e = nets[0](rec["h"], x, orientation, scale)
        logits.append(base.project(tail, rec, "internal", base.shifts(b)[:4]))
        signals.append(e[..., 3:])
    return (*primary, torch.stack(logits), torch.stack(signals))
