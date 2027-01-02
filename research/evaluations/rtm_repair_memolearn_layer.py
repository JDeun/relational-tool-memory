"""Train a small adapter inside the final frozen feedforward block."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

RANK = 8
SEED = 744701
STEPS = 80


@dataclass(frozen=True)
class Memory:
    past: torch.Tensor | None
    check: torch.Tensor | None

    def revise(self, past):
        # Rebuild both paths on the next read. Do not retain a stale pooled vector.
        return Memory(past, self.check)

    def read(self, choices, mode="joint"):
        if mode not in {"joint", "individual", "relation"}:
            raise ValueError("Unknown memory path")
        entries = [t for t in (self.past, self.check) if t is not None]
        if (
            not entries
            or choices.ndim != 3
            or choices.shape[1] != 2
            or any(t.shape != choices[:, 0].shape for t in entries)
        ):
            raise ValueError("Expected at least one aligned observation")
        stored = torch.stack(entries, 1)
        sq = (choices[:, :, None] - stored[:, None]).square()
        attention = (-32 * sq.sum(-1)).softmax(-1)
        local = (attention[..., None] * sq).sum(2)
        center = stored.mean(1, keepdim=True)
        spread = (stored - center).square().mean(1, keepdim=True)
        shared = (choices - center).square() / (1 + 1024 * spread)
        if mode == "relation":
            local = torch.zeros_like(local)
        if mode == "individual":
            shared = torch.zeros_like(shared)
        both = torch.cat((local, shared), dim=-1)
        return both[:, 1] - both[:, 0]


def rms(x):
    return x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


class Adapter(nn.Module):
    def __init__(self, n_features, width):
        super().__init__()
        self.encode = nn.Linear(n_features, RANK, bias=False)
        self.condition = nn.Linear(width, RANK, bias=False)
        self.write = nn.Linear(RANK, width, bias=False)
        nn.init.normal_(self.write.weight, std=0.02)

    def forward(self, key, h, gate=True):
        code = torch.tanh(32 * self.encode(key))
        if gate:
            code = code * (1 + 0.25 * torch.tanh(self.condition(h / rms(h))))
        return self.write(code)


class Direct(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.encode = nn.Linear(n_features, RANK, bias=False)
        self.output = nn.Linear(RANK, 1, bias=False)

    def forward(self, key):
        score = self.output(torch.tanh(32 * self.encode(key)))
        return torch.cat([score, -score], 1)


def response(net, tail, record, key, path):
    h = record["h"]
    if path == "direct":
        return net(key), None
    if path not in {"internal", "external", "ungated"}:
        raise ValueError("Unknown readout")
    value = net(key, h, gate=path != "ungated")
    if path == "external":
        delta = rms(record["final"]) * value
        final = record["final"] + delta
    else:
        delta = rms(h) * value
        final = tail.replay(h + delta, record["skip"], record["aux"])
    return tail.project(final), delta


def fit(tail, record, key, target, path):
    if key.shape[0] != 768 or target.shape != (768,) or len(record["h"]) != 768:
        raise ValueError("Use exactly the three development rotations")
    torch.manual_seed(SEED)
    size = key.shape[1]
    net = (
        Direct(size) if path == "direct" else Adapter(size, record["h"].shape[1])
    ).to(key.device)
    optim = torch.optim.AdamW(
        net.parameters(), lr=0.01, weight_decay=0.01, foreach=False
    )
    losses = []
    with torch.enable_grad():
        for _ in range(STEPS):
            optim.zero_grad(set_to_none=True)
            logits, _ = response(net, tail, record, key, path)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            optim.step()
            losses.append(loss.detach())
    curve = torch.stack(losses)
    if not torch.isfinite(curve).all():
        raise ValueError("Nonfinite training")
    return net.eval().requires_grad_(False), curve
