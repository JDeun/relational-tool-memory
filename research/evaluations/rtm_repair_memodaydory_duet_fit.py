"""Pair training on exactly one isolated intervention at a time."""

import hashlib

import numpy as np
import rtm_repair_memodaydory_duet_native as native
import torch
from rtm_repair_memodaydory_duet_posterior import posterior
from torch import nn
from torch.nn import functional as F

SEEDS = (991001, 991002)
BRANCHES = ("chosen", "orthogonal", "irrelevant", "edited")


def records(item, mode):
    """Replay a fresh ledger. Never expose the other probes to this prediction."""
    ix = {
        "chosen": 0,
        "orthogonal": 1,
        "irrelevant": 2,
        "edited": 0,
        "withdrawn": 0,
        "restored": 0,
    }[mode]
    past = item["past"]
    first, second = item["probes"][ix]
    u, s, y = second
    if (
        first[:2] != [u, 0]
        or s != 1
        or u == item["x"]
        or (ix == 0 and item["chosen"] != u)
    ):
        raise ValueError("Mismatched observation")
    ledger = {(m, t): v for m, t, v in [*past, first, second]}
    if mode in ("edited", "withdrawn", "restored"):
        ledger[u, 1] = 1 - y
    if mode in ("withdrawn", "restored"):
        del ledger[u, 1]
    if mode == "restored":
        ledger[u, 1] = y
    return [[m, t, v] for (m, t), v in ledger.items()]


def encode(x, obs):
    if len(obs) not in (4, 5) or [row[:2] for row in obs[:3]] != [
        [0, 0],
        [0, 1],
        [x, 0],
    ]:
        raise ValueError("Unexpected past")
    u = obs[3][0]
    if not 16 <= u < 32 or obs[3][1] != 0 or (len(obs) == 5 and obs[4][:2] != [u, 1]):
        raise ValueError("Expected a new pair")
    if any(type(row[2]) is not int or row[2] not in (0, 1) for row in obs):
        raise ValueError("Invalid outcome")

    def sign(b):
        return 2 * b - 1

    a = sign(obs[2][2])
    p = sign(obs[0][2] ^ obs[1][2])
    e = sign(obs[3][2] ^ obs[4][2]) if len(obs) == 5 else 0
    feats = []
    for j in range(4):
        left = sign((x >> j) & 1)
        right = sign((u >> j) & 1)
        feats.append([left, right, left * right, a, p, e, int(len(obs) == 5)])
    return feats


def features(rows, mode):
    return torch.tensor(
        [encode(r["x"], records(r, mode)) for r in rows], dtype=torch.float64
    )


class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(7, 32, dtype=torch.float64)
        self.last = nn.Linear(32, 64, dtype=torch.float64)

    def forward(self, v):
        h = self.first(v).tanh().mean(-2)
        return 4 * self.last(h).tanh() * v[..., 0, 6:7]


def expand(x):
    """One prompt per tool, mask and language. Repeat over sixteen histories."""
    if x.ndim != 2 or len(x) % 2:
        raise ValueError("Expected both languages")
    return (
        x.reshape(-1, 1, 2, x.size(-1)).expand(-1, 16, -1, -1).reshape(-1, x.size(-1))
    )


def contrasts(data, delta, w):
    """Exact scalar form of the sparse-state displacement for training."""
    z = data["z"].reshape(-1, 2, 64)
    shift = delta.unsqueeze(-2) * data["scale"]
    return ((z + shift).relu().square() - z.relu().square()) @ (data["down"].T @ w)


def objective(logits, y, paired):
    labels = y[:, None]
    loss = F.binary_cross_entropy_with_logits(logits[:3], labels.expand_as(logits[:3]))
    if paired:
        loss = loss + F.softplus(2 - (2 * labels - 1) * (logits[0] - logits[3])).mean()
    return loss


def train(data, inputs, y, seed, kind, *, steps=128):
    if seed not in SEEDS or kind not in ("chosen", "single", "memory"):
        raise ValueError("Unknown initial state or arm")
    torch.manual_seed(seed)
    writer = Writer()
    direct = kind == "memory"
    w = nn.Parameter(
        torch.zeros(64 if direct else data["down"].size(0), dtype=torch.float64)
    )
    params = [*writer.parameters(), w]
    opt = torch.optim.AdamW(params, lr=0.01, weight_decay=0.01, foreach=False)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        delta = writer(inputs)
        logits = (delta @ w).unsqueeze(-1) if direct else contrasts(data, delta, w)
        loss = objective(logits, y, kind != "single")
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
    return writer.eval(), w.detach()


def state_hash(state):
    return np.frombuffer(
        hashlib.sha256(state.contiguous().numpy()).digest(), dtype=np.uint8
    ).copy()


@torch.no_grad()
def infer(data, rows, models):
    out = {}
    for name, (writer, w) in models.items():
        out[name + "_read"] = w.numpy()
        for key, v in writer.state_dict().items():
            out[name + "_" + key] = v.numpy()

    writer, w = models["chosen"]
    for mode in (*BRANCHES, "withdrawn", "restored", "reverse", "zero"):
        feat = features(rows, "chosen" if mode in ("reverse", "zero") else mode)
        delta = writer(feat).repeat_interleave(2, dim=0)
        if mode == "reverse":
            delta.neg_()
        if mode == "zero":
            delta.zero_()
        if mode == "withdrawn" and torch.count_nonzero(delta):
            raise ArithmeticError("Incomplete observation moved state")
        pred = native.forward(data, delta, w)
        # Exact cancellation for a zero write avoids classifying roundoff.
        diff = pred["score"] - pred["plain"]
        if mode in ("zero", "withdrawn"):
            torch.testing.assert_close(diff, torch.zeros_like(diff), atol=1e-8, rtol=0)
            diff.zero_()
        out[mode] = diff.numpy()
        out[mode + "_delta"] = delta.numpy()
        if mode == "chosen":
            out["plain"] = pred["plain"].numpy()
            out["folded"] = (pred["folded"] - pred["plain"]).numpy()
            out["tangent"] = (pred["tangent"] - pred["plain"]).numpy()
            out["hashA"] = state_hash(pred["after"])
        if mode == "restored":
            out["hashB"] = state_hash(pred["after"])
        if mode == "zero":
            out["hashZero"] = state_hash(pred["after"])
        del pred

    f = features(rows, "chosen")
    writer, w = models["single"]
    pred = native.forward(data, writer(f).repeat_interleave(2, dim=0), w)
    out["single"] = (pred["score"] - pred["plain"]).numpy()
    del pred
    writer, w = models["memory"]
    out["memory"] = (writer(f) @ w).repeat_interleave(2).numpy()
    out["posterior"] = np.repeat(
        np.array(
            [posterior(r["x"], records(r, "chosen"))["prob"] for r in rows],
            dtype=np.float64,
        ),
        2,
    )
    return out


def prepare(net, states):
    if states.ndim != 4 or tuple(states.shape[:3]) != (16, 6, 2):
        raise ValueError("Unexpected cache")
    train, validation = states.flatten(0, 2).chunk(2)
    bank = native.fit(net, train, k=64)

    def gather(h, fit):
        d = {k: v.double() for k, v in native.prepare(net, h, bank).items()}
        d["z"] = expand(d["z"])
        if fit:
            del d["x"]
        else:
            d["x"] = expand(d["x"])
        return d

    return bank, gather(train, True), gather(validation, False)
