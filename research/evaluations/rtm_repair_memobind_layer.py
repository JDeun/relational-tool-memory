"""Distance-preserving read with a bounded hidden-state-dependent diagonal."""

import torch
from rtm_repair_memolearn_layer import rms
from torch import nn
from torch.nn import functional as F

SEED = 747501
STEPS = 80


def distances(past, probe, choices):
    if (
        probe.ndim != 2
        or choices.shape != (len(probe), 2, probe.shape[-1])
        or (past is not None and probe.shape != past.shape)
    ):
        raise ValueError("Unaligned observations")
    bank = probe[:, None] if past is None else torch.stack([past, probe], 1)
    squared = (choices[:, :, None] - bank[:, None]).square()
    attention = (-32 * squared.sum(-1)).softmax(-1)
    individual = (squared * attention[..., None]).sum(2)
    common = (choices - bank.mean(1, keepdim=True)).square()
    return individual[:, 1] - individual[:, 0], common[:, 1] - common[:, 0]


def mix(local, shared):
    return 0.25 * local + 0.75 * shared


class Bounded(nn.Module):
    def __init__(self, width, features):
        super().__init__()
        self.condition = nn.Linear(width, 8, bias=False)
        self.metric = nn.Linear(8, features, bias=False)
        self.direction = nn.Parameter(torch.empty(width))
        nn.init.zeros_(self.metric.weight)
        nn.init.normal_(self.direction, std=0.02)

    def diagonal(self, h):
        return 1 + 0.25 * torch.tanh(
            self.metric(torch.tanh(self.condition(h / rms(h))))
        )

    def forward(self, h, dist):
        if h.ndim != 2 or dist.shape != (len(h), self.metric.out_features):
            raise ValueError("Unaligned read")
        score = (self.diagonal(h) * dist).sum(1, keepdim=True)
        return torch.tanh(32 * score) * self.direction, score


def response(tail, rec, model, dist, external=False):
    h = rec["h"]
    change, score = model(h, dist)
    if external:
        end = rec["final"] + rms(rec["final"]) * change
    else:
        end = tail.replay(h + rms(h) * change, rec["skip"], rec["aux"])
    return tail.project(end), torch.cat([score, -score], dim=1)


def fit(tail, rec, dist, target, external=False):
    if dist.shape[0] != 768 or target.shape != (768,) or len(rec["h"]) != 768:
        raise ValueError("Use only 32 training pairs rotated three ways")
    torch.manual_seed(SEED)
    with torch.enable_grad():
        net = Bounded(rec["h"].shape[1], dist.shape[1]).to(dist.device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.01, weight_decay=0.01, foreach=False
        )
        losses = []
        for _ in range(STEPS):
            opt.zero_grad(set_to_none=True)
            y, _ = response(tail, rec, net, dist, external)
            loss = F.cross_entropy(y, target)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
    curve = torch.stack(losses)
    if not torch.isfinite(curve).all():
        raise ValueError("Invalid curve")
    return net.eval().requires_grad_(False), curve
