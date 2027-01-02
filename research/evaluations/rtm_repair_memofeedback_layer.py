"""R7536. Feed the absolute episodic response into the shared-relation write."""

import rtm_repair_memobranch_layer as parallel
import torch
from rtm_repair_memolearn_layer import rms
from torch import nn
from torch.nn import functional as F

MODES = ("feedback", "vector", "external", "direct")
measure = parallel.measure


class Write(parallel.Write):
    def __init__(self, width, features, split):
        super().__init__(width, features, split)
        self.gate = nn.Linear(width, 2, bias=False)
        nn.init.zeros_(self.gate.weight)

    def components(self, h, dist):
        # Index order of the old layer is episode, relation, episode, relation.
        _, z = super().forward(h, dist)
        t = torch.tanh(32 * z) / 2
        episode = t[:, ::2] @ self.direction[::2]
        return episode, t[:, 1::2], z

    def combine(self, episode, relation, change):
        scale = 1 + torch.tanh(self.gate(change.abs() / rms(change)))
        step = episode + (relation * scale) @ self.direction[1::2]
        return step, scale


def response(tail, rec, net, dist, mode):
    if mode not in (*MODES, "disabled"):
        raise ValueError("Unknown reader")
    h = rec["h"]
    episode, relation, z = net.components(h, dist)

    def final(step):
        return tail.replay(h + rms(h) * step, rec["skip"], rec["aux"])

    end = rec["replayed"]
    if mode == "feedback":
        change = final(episode) - end
    elif mode == "disabled":
        change = torch.zeros_like(episode)
    else:
        change = episode
    step, scale = net.combine(episode, relation, change)
    if mode == "external":
        logits = tail.project(end + rms(end) * step)
    elif mode == "direct":
        score = 32 * (step * (1 + torch.tanh(h / rms(h)))).mean(1)
        logits = torch.stack([score, -score], 1)
    else:
        logits = tail.project(final(step))
    return logits, scale, z


def fit(tail, rec, dist, target, mode, split):
    if (
        mode not in MODES
        or len(dist) != 768
        or target.shape != (768,)
        or len(rec["h"]) != 768
    ):
        raise ValueError("Expected the original 768 development rows")
    torch.manual_seed(parallel.SEED)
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
