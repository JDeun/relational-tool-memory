"""Online conditional weights for two lightweight cause predictors.

Every record remains available as a separate input. Fast weights are learned
via backpropagation through the causal updates, with a closed-form control.
"""

from itertools import combinations

import numpy as np
import torch
from failure_world import SEED, TRAIN
from torch import nn
from torch.nn import functional as F


def inputs(past, query):
    """Construct all 12 public candidate partitions, without any hidden labels."""
    rows = np.concatenate([past[:, :, :4], query[:, None]], 1)
    left, right = np.array(list(combinations(range(4), 2))).T
    a, b = rows[:, :, left], rows[:, :, right]
    k = np.concatenate((a ^ b, 2 * a + b), 2).transpose(0, 2, 1)
    batch, count, t = k.shape
    cause = np.zeros((batch, t, 3), dtype=np.float32)
    cause[:, :-1] = np.eye(3, dtype=np.float32)[past[:, :, 4]]
    raw = np.zeros((batch, t, 10), dtype=np.float32)
    raw[:, :, :3] = cause
    raw[:, :-1, 3:5] = past[:, :, 5:]
    raw[:, :, 5] = np.linspace(-1, 1, t)
    raw[:, -1, 6] = 1
    raw[:, :, 7] = (rows == query[:, None]).all(2)
    features = raw[:, None].repeat(count, 1)
    features[:, :6, :, 8] = 1
    features[:, :, :, 9] = k == k[:, :, -1, None]
    return (
        torch.from_numpy(features),
        torch.from_numpy(np.eye(4, dtype=np.float32)[k]),
        torch.from_numpy(cause),
    )


def online(keys, labels, eta):
    """Two linear predictors. Read before writing, including at the query."""
    b, m, t, d = keys.shape
    weights = keys.new_zeros((b, m, d, len(eta), 3))
    reads = []
    for i in range(t):
        key = keys[:, :, i, :, None, None]
        prev = (weights * key).sum(2)
        reads.append(prev)
        if i + 1 < t:
            residual = labels[:, None, i, None, :] - 1 / 3 - prev
            weights = weights + key * (eta[:, None] * residual)[:, :, None]
    return torch.stack(reads, dim=2).flatten(3)


def expansion(keys, labels, eta):
    """Reconstruct each read outside the scan from all past matching records."""
    same = (keys @ keys.transpose(-1, -2)).tril(-1)
    newer = same.flip(-1).cumsum(-1).flip(-1) - same
    factors = eta * (1 - eta) ** newer.unsqueeze(-1)
    observations = (labels - 1 / 3)[:, None, None]
    return ((factors * same.unsqueeze(-1)).transpose(-1, -2) @ observations).flatten(3)


class Router(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.raw = nn.Linear(10, 24)
        self.change = nn.Linear(6, 24, bias=False)
        self.speed = nn.Parameter(torch.tensor([-1.5, 0.9]))
        self.gate = nn.GRU(24, 24, batch_first=True) if architecture == "gru" else None
        self.output = nn.Sequential(nn.Linear(24 * 4, 48), nn.SiLU(), nn.Linear(48, 4))

    def forward(self, features, keys, cause, mode="inside"):
        if mode == "reverse_order":
            ix = list(range(keys.shape[2] - 2, -1, -1)) + [keys.shape[2] - 1]
            features = features[:, :, ix].clone()
            features[:, :, :, 5] = torch.linspace(-1, 1, len(ix))
            keys = keys[:, :, ix]
            cause = cause[:, ix]
        eta = torch.sigmoid(self.speed)
        op = expansion if mode == "expanded" else online
        reads = op(keys, cause, eta)
        delta = self.change(reads)
        x = self.raw(features)
        if mode == "late":
            h = F.silu(x) + delta
        elif mode == "off":
            h = F.silu(x)
        elif mode == "negative":
            h = F.silu(x - delta)
        elif mode in ("inside", "expanded", "reverse_order"):
            h = F.silu(x + delta)
        else:
            raise ValueError(mode)
        if self.gate is not None:
            h = self.gate(h.flatten(0, 1))[0].reshape_as(h)
        history = h[:, :, :-1]
        select = features[:, :, :-1, 9:10]
        matched = (history * select).sum(2) / select.sum(2).clamp_min(1)
        summary = torch.cat(
            (history.mean(2), history[:, :, -6:].mean(2), matched, h[:, :, -1]), dim=-1
        )
        scores = self.output(summary)
        weight = F.softmax(scores[:, :, 3], dim=1)
        prob = (weight[:, :, None] * F.softmax(scores[:, :, :3], dim=-1)).sum(1)
        return prob, weight


def learn(data, split, architecture, mode):
    past, query, cause = data
    torch.manual_seed(SEED[split] + (2 if architecture == "gru" else 3))
    model = Router(architecture)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.001)
    assert len(query) == TRAIN
    for i in range(0, len(query), 64):
        sl = slice(i, i + 64)
        opt.zero_grad()
        p, _ = model(*inputs(past[sl], query[sl]), mode)
        loss = F.nll_loss(torch.log(p.clamp_min(1e-12)), torch.from_numpy(cause[sl]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model.eval()


@torch.no_grad()
def predict(model, mode, past, query):
    rows = []
    for i in range(0, len(past), 64):
        sl = slice(i, i + 64)
        p, w = model(*inputs(past[sl], query[sl]), mode)
        rows.append((p.numpy(), w.numpy()))
    prob, attention = map(np.vstack, zip(*rows, strict=True))
    prob = prob.astype(np.float64)
    return prob / prob.sum(1, keepdims=True), attention
