"""FLINT. Learn desired read changes before synthesizing protected writes."""

import json

import rtm_repair_memodaydory_coral as c
import rtm_repair_memodaydory_jade as j
import torch
from rtm_repair_memodaydory_jade import g, r, u


def effects(x, t):
    vec = t[:22].reshape(11, 2)
    first = x[:, :3, None] * vec[:3]
    last = (x[:, 3:] @ vec[3:])[:, None]
    return torch.cat((first, last), 1)


def vectors(seed, count, cap=None):
    vec = c.axes(seed, count)
    if cap is None:
        return vec
    ref = c.axes(seed, 0).norm(dim=1, keepdim=True)
    return vec * (cap * ref / vec.norm(dim=1, keepdim=True)).clamp(max=1)


def write(ctx, x, t, seed, count, cap=None):
    vec = vectors(seed, count, cap)
    return ctx.mem.previous.state + vec[None, :, :, None] * effects(x, t)[:, :, None, :]


def direct(ctx, x, t, factors=None):
    mem = ctx.mem
    raw = mem.offset + (mem.previous.state * mem.direction[..., None]).sum(-2)
    delta = effects(x, t)
    if factors is not None:
        delta = delta * factors[None, :, None]
    return j.head(g.end(ctx.net, mem, raw + delta), t)


def fit(ctx, x, target, mass, seed):
    rng = torch.Generator().manual_seed(seed * 100 + 29)
    t = torch.cat(
        [
            0.025 * torch.randn(22, dtype=u.DT, generator=rng),
            0.25 * torch.randn(18, dtype=u.DT, generator=rng),
        ]
    ).requires_grad_()
    opt = torch.optim.Adam([t], lr=0.025, foreach=False)
    for _ in range(256):
        opt.zero_grad(set_to_none=True)
        err = 0.74 + 0.24 * direct(ctx, x, t) - target
        loss = mass @ err.square().mean(1)
        loss.backward()
        opt.step()
    g.require(bool(t.isfinite().all()), "diverged")
    return t.detach().tolist()


def train(seed):
    data = [r.sample(seed, k) for k in (0, 1)]
    y, mass, _ = zip(*(r.m.supervision(row) for row in data), strict=True)
    ctx = j.q.context(seed, 80)
    args = (j.features(torch.arange(80)), torch.cat(y), torch.cat(mass) / 2, seed)
    weights = {"pulse": fit(ctx, *args)}
    for k in r.DIMS:
        weights[k] = r.train((ctx.net, ctx.mem), *args, k)
    return {"seed": seed, "weights": weights, "counts": [v["counts"] for v in data]}


if __name__ == "__main__":
    u.setup()
    print(
        json.dumps(
            [train(seed) for seed in (1684101, 1684102, 1684103)],
            sort_keys=True,
            allow_nan=False,
        )
    )
