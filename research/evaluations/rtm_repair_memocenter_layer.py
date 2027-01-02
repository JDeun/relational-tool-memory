"""R7551. Center the response across width and test explicit source priorities."""

import rtm_repair_memofeedback_layer as original
import torch
from rtm_repair_memolearn_layer import rms
from torch.nn import functional as F

MODES = original.MODES
measure = original.measure
response = original.response


class Write(original.Write):
    def combine(self, episode, relation, change):
        x = change.abs()
        y = (x - x.mean(-1, keepdim=True)) / (rms(change) * change.shape[-1] ** 0.5)
        scale = 1 + torch.tanh(self.gate(y))
        return episode + (relation * scale) @ self.direction[1::2], scale


def weighted(a, b, q, priority):
    if (
        priority not in (0, 1)
        or a.shape != b.shape
        or q.shape != (len(a), 2, a.shape[-1])
    ):
        raise ValueError("Invalid source priority")
    # Put the preferred record first so that swapping records and priority
    # together has exactly the same floating-point behavior.
    first, second = (a, b) if priority == 0 else (b, a)
    bank = torch.stack([first, second], 1)
    squared = (q[:, :, None] - bank[:, None]).square()
    prior = bank.new_tensor([0.8, 0.2])
    att = (-32 * squared.sum(-1) + prior.log()).softmax(-1)
    local = (squared * att[..., None]).sum(2)
    common = (q - (0.8 * first + 0.2 * second)[:, None]).square()
    dist = torch.stack((local[:, 1] - local[:, 0], common[:, 1] - common[:, 0]), 1)
    return dist.masked_fill((q[:, 0] == q[:, 1]).all(-1, keepdim=True)[:, None], 0)


def fixed(tail, rec, net, dist, scale):
    if (
        scale.shape != (2,)
        or not torch.isfinite(scale).all()
        or (scale < 0).any()
        or (scale > 2).any()
    ):
        raise ValueError("Need a frozen training mean")
    h = rec["h"]
    episode, relation, _ = net.components(h, dist)
    step = episode + (relation * scale) @ net.direction[1::2]
    return tail.project(tail.replay(h + rms(h) * step, rec["skip"], rec["aux"]))


def fit(tail, rec, dist, target, mode, split):
    if (
        mode not in MODES
        or len(dist) != 768
        or target.shape != (768,)
        or len(rec["h"]) != 768
    ):
        raise ValueError("Expected the original 768 development rows")
    torch.manual_seed(original.parallel.SEED)
    with torch.enable_grad():
        net = Write(rec["h"].shape[-1], dist.shape[-1], split).to(dist.device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.01, weight_decay=0.01, foreach=False
        )
        curve = []
        for _ in range(80):
            opt.zero_grad(set_to_none=True)
            y, _, _ = response(tail, rec, net, dist, mode)
            loss = F.cross_entropy(y, target)
            loss.backward()
            opt.step()
            curve.append(loss.detach())
    values = torch.stack(curve)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite objective")
    return net.eval().requires_grad_(False), values
