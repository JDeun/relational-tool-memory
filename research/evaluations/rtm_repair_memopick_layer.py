"""A three-way observation gate with bounded writes and a shared ablation protocol."""

import rtm_repair_memolearn_layer as legacy
import torch
from torch import nn

LIMIT = 0.025


def features(keys):
    if keys.ndim != 3 or keys.shape[1:] != (3, 19):
        raise ValueError("Need three independent evidence channels")
    a, b, c = keys.unbind(1)
    return torch.cat([a.abs(), b.abs(), c.abs(), a * b, a * c, b * c], 1)


class Reader(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        if mode not in ("internal", "external", "direct", "static"):
            raise ValueError("Unknown readout")
        self.mode = mode
        self.weights = nn.Sequential(nn.Linear(114, 16), nn.Tanh(), nn.Linear(16, 3))
        self.head = legacy.Direct(19) if mode == "direct" else legacy.Adapter(19, width)
        if mode == "static":
            self.weights.requires_grad_(False)

    def gate(self, keys, channel=None):
        if self.mode == "static":
            channel = 2
        if channel is None:
            return self.weights(features(keys)).softmax(-1)
        if channel not in (0, 1, 2):
            raise ValueError("Unknown memory channel")
        weights = keys.new_zeros((len(keys), 3))
        weights[:, channel] = 1
        return weights

    def forward(self, tail, rec, keys, channel=None):
        gate = self.gate(keys, channel)
        mixed = (gate[:, :, None] * keys).sum(1) / 32
        if self.mode == "direct":
            return self.head(mixed), None, gate
        h = rec["h"]
        step = self.head(mixed, h)
        relative = LIMIT * torch.tanh(step / LIMIT)
        if self.mode == "external":
            delta = legacy.rms(rec["final"]) * relative
            final = rec["final"] + delta
        else:
            delta = legacy.rms(h) * relative
            final = tail.replay(h + delta, rec["skip"], rec["aux"])
        return tail.project(final), delta, gate


def fit(tail, rec, keys, mass, path):
    if keys.shape != (1024, 3, 19) or mass.shape != (1024, 2) or len(rec["h"]) != 1024:
        raise ValueError("Expected earlier observations only")
    if not (mass >= 0).all() or abs(mass.sum() - 256) > 0.001:
        raise ValueError("Invalid mass")
    torch.manual_seed(784001)
    net = Reader(tail.width, path).to(keys.device)
    opt = torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad),
        lr=0.01,
        weight_decay=0.01,
        foreach=False,
    )
    losses = []
    with torch.enable_grad():
        for _ in range(80):
            opt.zero_grad(set_to_none=True)
            logits, _, _ = net(tail, rec, keys)
            loss = -(mass * logits.log_softmax(-1)).sum() / mass.sum()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
    return net.eval().requires_grad_(False), torch.stack(losses)
