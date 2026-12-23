"""Value-independent rank-one internal selector and equal-width external readout."""

import math

import rtm_repair_memodaycontext_layer as baseline
import rtm_repair_memodayscope_layer as original
import torch
from torch import nn
from torch.nn import functional as F

rms = original.rms
pick = original.pick


def feature(a, b, key):
    x = a[key].float() - b[key].float()
    return x / rms(x)


def proxy(a, b, weights):
    return original.linear(feature(a, b, "h"), weights[0]).tanh()


def steer(tail, a, b, weights):
    gate = proxy(a, b, weights)
    edit = gate[:, None] * weights[1]
    left, da = original.source_logits(tail, a, edit)
    right, db = original.source_logits(tail, b, -edit)
    return (
        original.contrast(left, right),
        torch.stack((left, right)),
        torch.stack((da, db)),
        gate,
    )


def matched(a, b, weights):
    score = feature(a, b, "h") @ weights[0] + feature(a, b, "final") @ weights[1]
    return score / math.sqrt(2 * weights.shape[-1])


def fit(tail, a, b, signs, seed, mode):
    if (
        mode not in ("rank", "matched")
        or signs.shape != (128,)
        or signs.dtype != torch.long
        or (signs.abs() != 1).any()
        or any(c[k].shape != (128, tail.width) for c in (a, b) for k in ("h", "final"))
    ):
        raise ValueError("Expected one signed training label per notice")
    device = signs.device
    torch.manual_seed(seed)
    weights = nn.Parameter(torch.randn((2, tail.width), device=device) * 0.01)
    opt = torch.optim.AdamW([weights], lr=0.004, weight_decay=0.01, foreach=False)
    history = []
    with torch.enable_grad():
        for step, index in enumerate(baseline.schedule(seed, device)):
            if step in (256, 352):
                opt.param_groups[0]["lr"] *= 0.35
            p = index // 32
            left, right = pick(a, p), pick(b, p)
            if mode == "rank":
                margin = steer(tail, left, right, weights)[0]
            else:
                margin = matched(left, right, weights)
            loss = F.binary_cross_entropy_with_logits(margin, (signs[p] > 0).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append(loss.detach())
    return weights.detach(), torch.stack(history)
