"""REGULUS. Anchor a learned rank-one change on the latest observation."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_umbra as u
import torch
from rtm_repair_memodaydory_umbra import g

SEEDS = (1654101, 1654102, 1654103)
PLACE = ("matrix", "before", "after")
DIRECT = ("linear", "quadratic", "nonlinear")
DIMS = {"matrix": 72, "before": 60, "after": 60, **{k: u.MODELS[k] for k in DIRECT}}


class Case(NamedTuple):
    x: torch.Tensor
    net: object
    mem: object
    raw: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    odds: torch.Tensor


def read(net, mem, out):
    grouped = net.norm((out.flatten(1) * mem.gate).reshape(len(out), 2, 4))
    layer = g.cache._MIX
    return mem.slot + net.linear(
        layer + "out_proj", grouped.flatten(1) * net.w[layer + "norm.weight"]
    )


def context(seed, x):
    net = g.network(seed)
    evidence = x.new_zeros(len(x), 8)
    evidence[:, 0] = 2 * x[:, -1] - 1
    mem = g.memory(net, evidence)
    raw = mem.offset + (mem.previous.state * mem.direction[..., None]).sum(-2)
    first = read(net, mem, raw)
    second = net.layer(first[:, None], 1)[:, 0]
    odds = torch.where(
        x[:, -1].bool(), x.new_tensor(math.log(49 / 37)), x.new_tensor(-math.log(13))
    )
    return Case(x, net, mem, raw, first, second, odds)


def correction(ctx, t, key):
    x, net, mem, raw, first, second, _ = ctx
    if key in DIRECT:
        z = 2 * x - 1
        if key == "quadratic":
            i, j = torch.triu_indices(8, 8, offset=1)
            z = torch.cat((z, z[:, i] * z[:, j]), 1)
        if key == "nonlinear":
            z = (z @ t[:64].view(8, 8) + t[64:72]).tanh()
            t = t[72:]
        return z @ t[:-1] + t[-1]
    strength = (u.sequence(x, t) @ t[40:44]).tanh()
    if key in ("matrix", "exact"):
        left = t[44:56].reshape(4, 3)
        right = t[56:64].reshape(4, 2)
        if key == "matrix":
            state = mem.previous.state + strength[:, None, None, None] * (
                left[:, :, None] * right[:, None, :]
            )
            active = mem.offset + (state * mem.direction[..., None]).sum(-2)
        else:
            # Project the single update into the same query instead of storing it.
            scale = (mem.direction * left).sum(-1) * strength[:, None]
            active = raw + scale[..., None] * right
        delta = g.end(net, mem, active) - second
    elif key == "before":
        active = first + strength[:, None] * t[44:52]
        delta = net.layer(active[:, None], 1)[:, 0] - second
    elif key == "after":
        delta = (second + strength[:, None] * t[44:52]) - second
    else:
        raise ValueError(key)
    return delta @ t[-8:]


def fit(ctx, key, counts, targets, seed):
    rng = torch.Generator().manual_seed(100 * seed + 42)
    t = (0.25 * torch.randn(DIMS[key], dtype=u.DT, generator=rng)).requires_grad_()
    opt = torch.optim.Adam([t], lr=0.025, foreach=False)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        pred = torch.sigmoid(ctx.odds + correction(ctx, t, key))
        diff = 0.74 + 0.24 * pred - targets
        loss = counts.double() @ diff.square() / counts.sum()
        loss.backward()
        opt.step()
    g.require(bool(t.isfinite().all()), "nonfinite")
    return t.detach().tolist()


def train(seed):
    counts, targets = u.sample(seed)
    ctx = context(seed, u.bits())
    return {
        "seed": seed,
        "n": int(counts.sum()),
        "distinct": int((counts > 0).sum()),
        "weights": {k: fit(ctx, k, counts, targets, seed) for k in DIMS},
    }


if __name__ == "__main__":
    u.setup()
    print(json.dumps([train(seed) for seed in SEEDS], allow_nan=False, sort_keys=True))
