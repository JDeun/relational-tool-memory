"""A zero-initialized numeric projection in the learned three-path memory reader."""

import rtm_repair_memopick_layer as prior
import torch
from torch import nn

legacy, LIMIT = prior.legacy, prior.LIMIT
PATHS = (
    "internal",
    "position",
    "external",
    "direct",
    "constant",
    "previous",
    "wide",
    "transform",
)
MASKS = ((1, 0, 0), (1, 0, 1), (1, 1, 0), (0, 1, 1))


class Reader(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        if mode not in PATHS:
            raise ValueError("Missing path")
        self.mode = mode
        if mode == "wide":
            size = 1891 + 8 * (57 + 2 * width)
            rank = size // 172
            self.wide = nn.Sequential(
                nn.Linear(171, rank, bias=False),
                nn.Tanh(),
                nn.Linear(rank, 1, bias=False),
            )
            return
        self.base = prior.Reader(width, "direct" if mode == "direct" else "internal")
        if mode != "previous":
            self.extra = nn.Linear(38, 8, bias=False)
            nn.init.zeros_(self.extra.weight)

    def forward(self, tail, rec, keys, channel=None):
        if keys.shape[1:] != (3, 57):
            raise ValueError("Need three evidence streams")
        if self.mode == "wide":
            score = self.wide(keys.flatten(1))
            return torch.cat((score, -score), -1), None, None
        original = keys[:, :, :19]
        if self.mode == "previous":
            return self.base(tail, rec, original)
        mask = (1, 1, 1)
        if self.mode == "position":
            mask = MASKS[2]
        if self.mode == "transform":
            mask = MASKS[1]
        if channel is not None:
            if self.mode != "internal" or channel not in range(4):
                raise ValueError("Invalid ablation")
            mask = MASKS[channel]
        gate = self.base.gate(original)
        mixed = (gate[:, :, None] * keys).sum(1)
        extras = torch.cat([mask[1] * mixed[:, 19:33], mask[2] * mixed[:, 33:]], -1)
        head = self.base.head
        code = torch.tanh(mask[0] * head.encode(mixed[:, :19]) + self.extra(extras))
        if self.mode == "direct":
            score = head.output(code)
            return torch.cat([score, -score], 1), None, gate
        h = rec["h"]
        state = torch.ones_like(h) if self.mode == "constant" else h
        code = code * (1 + 0.25 * torch.tanh(head.condition(state / legacy.rms(state))))
        relative = LIMIT * torch.tanh(head.write(code) / LIMIT)
        if self.mode == "external":
            final = tail.replay(h, rec["skip"], rec["aux"])
            delta = legacy.rms(final) * relative
            final = final + delta
        else:
            delta = legacy.rms(h) * relative
            final = tail.replay(h + delta, rec["skip"], rec["aux"])
        return tail.project(final), delta, gate


def fit(tail, rec, keys, mass, path):
    if keys.shape != (1024, 3, 57) or mass.shape != (1024, 2) or len(rec["h"]) != 1024:
        raise ValueError("Unexpected development set")
    if (
        not (mass >= 0).all()
        or abs(mass.sum() - 256) > 0.001
        or not torch.equal(mass[::2], mass[1::2].flip(1))
    ):
        raise ValueError("Invalid weights")
    torch.manual_seed(784001)
    net = Reader(tail.width, path).to(keys.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.01, foreach=False)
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
