"""R7738/39. Intervene only at the query input of the feature weighting map."""

import numpy as np
import rtm_repair_memoselective_layer as base
import torch
from rtm_repair_memolearn_layer import rms

MODES, restore, Joint, measure = base.MODES, base.restore, base.Joint, base.measure


def sources(h, archived):
    if (
        h.ndim != 2
        or h.shape[0] % 2
        or archived.ndim != 2
        or archived.shape[1] != h.shape[1]
        or not len(archived)
    ):
        raise ValueError("Need aligned context widths and paired displays")
    mean = torch.as_tensor(
        np.mean(archived, axis=0, dtype=np.float64), dtype=h.dtype, device=h.device
    )
    return torch.zeros_like(h), mean[None].expand_as(h), h.roll(len(h) // 2, 0)


def weights(net, h):
    return 1 + 0.5 * torch.tanh(net.metric(torch.tanh(net.context(h / rms(h)))))


def differences(net, h, controls):
    w = weights(net, h)
    stats = []
    for c in controls:
        delta = abs(w - weights(net, c))
        stats.append(torch.stack([delta.mean(1), delta.amax(1)], 1))
    return torch.stack(stats).cpu().numpy()


def paths(tail, rec, nets, controls, x, orientation):
    primary = base.paths(tail, rec, nets, x, orientation)
    logits = []
    signals = []
    for h in controls:
        _, b, e = nets[0](h, x, orientation)
        # The original residual stream, skip and output head are never exchanged.
        logits.append(base.project(tail, rec, "internal", base.shifts(b)[:4]))
        signals.append(e[..., 3:])
    return (*primary, torch.stack(logits), torch.stack(signals))
