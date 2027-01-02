"""JADE. Let the first memory read scale a late verification write."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_quartz as q
import torch
from rtm_repair_memodaydory_quartz import g, r, u


class Read(NamedTuple):
    early: torch.Tensor | None
    late: torch.Tensor | None
    strength: torch.Tensor
    prediction: torch.Tensor


def features(ids):
    return r.inputs(ids % 40, (ids // 40).to(u.DT)[:, None])


def head(hidden, t):
    return r.b.head(hidden, t)


def direct(net, mem, coef, x, t):
    left, right = r.factors(t)
    source = mem.direction[:, [0, 1, 2] + [3] * 8]
    scales = (source * left).sum(-1) * x
    raw = mem.offset + (mem.previous.state * mem.direction[..., None]).sum(-2)
    if coef is None:
        extra = torch.cat(
            (scales[:, :3, None] * right[:3], torch.zeros_like(raw[:, 3:])), 1
        )
    else:
        last = (scales[:, 3:] @ right[3:]) * coef[:, None]
        extra = torch.cat((torch.zeros_like(raw[:, :3]), last[:, None]), 1)
    return g.end(net, mem, raw + extra)


def distributed(ctx, x, t, key, mode="matrix"):
    if mode == "remove":
        x = torch.zeros_like(x)
    elif mode == "reverse":
        x = -x
    elif mode == "drop":
        x = torch.cat((x[:, :3], 0 * x[:, 3:]), 1)
    elif mode not in ("matrix", "literal", "exact"):
        raise ValueError("mode")
    if mode == "exact":
        early = late = None
        h = direct(ctx.net, ctx.mem, None, x, t)
    else:
        base = ctx.mem.previous.state
        first, last = r.update(x, t)
        early = torch.cat((base[:, :3] + first, base[:, 3:]), 1)
        h = (
            q.literal(ctx.net, ctx.mem.previous, ctx.mem.slot, early)
            if mode == "literal"
            else q.reduced(ctx.net, ctx.mem, early)
        )
    if key == "fixed":
        strength = torch.ones_like(h[:, 0])
    elif key == "gated":
        strength = 2 * (h @ t[55:63] + t[63]).sigmoid()
    else:
        raise ValueError("key")
    if mode == "exact":
        final = direct(ctx.second, q.resolve(ctx, h), strength, x, t)
    else:
        previous = ctx.previous.state
        change = last * strength[:, None, None, None]
        late = torch.cat((previous[:, :3], previous[:, 3:] + change), 1)
        final = (
            q.literal(ctx.second, ctx.previous, h, late)
            if mode == "literal"
            else q.reduced(ctx.second, q.resolve(ctx, h), late)
        )
    return Read(early, late, strength, head(final, t))


def fit(ctx, x, target, mass, seed, key):
    rng = torch.Generator().manual_seed(100 * seed + 11)
    # Identical start for the shared weights, both gates initially at unity.
    initial = 0.25 * torch.randn(73, dtype=u.DT, generator=rng)
    if key == "gated":
        initial = torch.cat((initial[:55], torch.zeros(9, dtype=u.DT), initial[55:]))
    t = initial.requires_grad_()
    opt = torch.optim.Adam([t], lr=0.025, foreach=False)
    for _ in range(256):
        opt.zero_grad(set_to_none=True)
        y = distributed(ctx, x, t, key).prediction
        err = 0.74 + 0.24 * y - target
        loss = mass @ err.square().mean(1)
        loss.backward()
        opt.step()
    g.require(bool(t.isfinite().all()), "nonfinite")
    return t.detach().tolist()


def train(seed):
    data = [r.sample(seed, k) for k in (0, 1)]
    y, mass, _ = zip(*(r.m.supervision(item) for item in data), strict=True)
    ctx = q.context(seed, 80)
    x = features(torch.arange(80))
    args = (x, torch.cat(y), torch.cat(mass) / 2, seed)
    weights = {k: fit(ctx, *args, k) for k in ("fixed", "gated")}
    for k in r.DIMS:
        weights[k] = r.train((ctx.net, ctx.mem), *args, k)
    return {
        "seed": seed,
        "weights": weights,
        "counts": [item["counts"] for item in data],
    }


if __name__ == "__main__":
    u.setup()
    print(
        json.dumps([train(seed) for seed in q.SEEDS], sort_keys=True, allow_nan=False)
    )
