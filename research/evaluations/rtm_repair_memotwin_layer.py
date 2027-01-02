"""Learn a condition reader at the write site and mask by observed experience."""

import numpy as np
import torch
from rtm_repair_memopair_support import table
from rtm_repair_memoplaceone_layer import _hidden, _write
from rtm_repair_memosplit_layer import Split
from torch.nn import functional as F

ARMS = (
    "one0",
    "one1",
    "repeat0",
    "hard0",
    "hard1",
    "without",
    "free0",
    "free1",
    "stale0",
    "stale1",
    "both00",
    "both01",
    "both10",
    "both11",
)


def questions(y):
    rules = table()
    dist = (y[:, None] != rules).sum(-1)
    support = (dist == 1) | (dist == 3)
    if not ((dist == 1).sum(1) == 1).all() or not (support.sum(1) == 4).all():
        raise ValueError("Expected a supported episode")
    choice = (support @ rules == 2).argmax(-1)
    follow = np.empty((len(y), 2), int)
    for bit in (0, 1):
        remaining = support & (rules[:, choice].T == bit)
        follow[:, bit] = (remaining @ rules == 1).argmax(-1)
    return support, choice, follow


def mask(support, choice, follow, arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    if arm == "without":
        return support
    rules = table()
    first = int(arm[-2] if arm.startswith("both") else arm[-1])
    matches = rules[:, choice].T == first
    if arm.startswith("free"):
        return matches
    if arm.startswith("stale"):
        return ~support & matches
    if arm.startswith("both"):
        matches &= rules[:, follow[:, first]].T == int(arm[-1])
    return support & matches


def features(h, bounds):
    positions = torch.arange(h.shape[1], device=h.device)[None, :]
    in_span = (positions >= bounds[:, :1]) & (positions < bounds[:, 1:])
    mean = (h.float() * in_span[..., None]).sum(1) / in_span.sum(1, keepdim=True)
    return torch.stack([mean, h[:, -1].float()], dim=1)


def unit(x):
    return F.normalize(x.double(), dim=-1, eps=1e-30)


class Reader(torch.nn.Module):
    def __init__(self, train, label):
        super().__init__()
        first = unit(train)
        self.register_buffer("center", first.mean(0))
        z = self.transform(train)
        y = F.one_hot(label, 8).double().repeat_interleave(8, 0)
        gram = z @ z.T
        coef = torch.linalg.solve(
            gram + 0.1 * torch.eye(len(z), dtype=z.dtype, device=z.device), y
        )
        self.register_buffer("direction", z.T @ coef)

    def transform(self, pair):
        return unit(unit(pair) - self.center).flatten(1) * (2.0**-0.5)

    def forward(self, pair):
        return self.transform(pair) @ self.direction


class Writer(Split):
    def attention(self, h, x, arm):
        if arm == "hard":
            chosen = F.one_hot(x[:, 5:13].argmax(1), 8).float()
        else:
            chosen = (8 * x[:, 5:13]).softmax(1)
        return chosen.reshape(-1, 4, 2)


def execute(
    net,
    block,
    tokens,
    bounds,
    ids,
    reader=None,
    writer=None,
    bits=None,
    eligible=None,
    hard=False,
):
    calls = []

    def hook(_, args, kwargs):
        if calls:
            raise RuntimeError("Repeated memory write")
        h = _hidden(args, kwargs)
        pair = features(h, bounds)
        if reader is None:
            calls.append(pair)
            return None
        score = reader(pair)
        calls.append(score)
        visible = score.float().masked_fill(~eligible, -torch.inf)
        x = torch.cat((bits, visible, torch.zeros_like(bits)), dim=1)
        change = writer(h[:, -1], x, "hard" if hard else "soft").sum(1)
        return _write(args, kwargs, h, change)

    with block.register_forward_pre_hook(hook, with_kwargs=True):
        out = net(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1]
    return out.index_select(1, ids).float(), calls[0]
