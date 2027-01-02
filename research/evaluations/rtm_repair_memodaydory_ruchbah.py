"""RUCHBAH. Interpolate only the verification head using event identity evidence."""

import json

import rtm_repair_memodaydory_elnath as e
import rtm_repair_memodaydory_megrez as m
import torch
from rtm_repair_memodaydory_megrez import b, g, u

SEEDS = (1674101, 1674102, 1674103)
DIMS = {"matrix": 73, "linear": 24, "nonlinear": 114, "output": 106}


def sample(seed, same, n=65536):
    rng = torch.Generator().manual_seed(seed * 100 + int(same))

    def draw(*dims):
        return torch.rand(n, *dims, generator=rng, dtype=u.DT)

    process = draw(1) < 0.5
    rate = torch.where(draw(1) < 0.5, 1, 7)
    s = torch.cat([draw(1) < 0.5, 8 * draw(8) < rate], 1).cumsum(1).remainder(2).bool()
    redraw = draw(2) < 0.25
    obs, repeated, target = e.channels(s, process, draw(9) < 0.25, redraw)
    if not same:
        repeated = s[:, 6:8] ^ redraw
    hist = e.measure(obs[:, :8], draw(8))[:, 5:8]
    probes = e.measure(repeated, draw(2))
    aux = e.measure(target.unsqueeze(-1), draw(2, 32)).sum(-1)
    counts, hits = e.collapse(hist, probes, aux)
    return {"counts": counts, "hits": hits}


def inputs(ids, p):
    x = m.features(ids)
    return torch.cat([x[:, :3], (1 - p) * x[:, 3:], p * x[:, 3:]], 1)


def factors(t):
    return t[:33].reshape(11, 3), t[33:55].reshape(11, 2)


def update(x, t):
    left, right = factors(t)
    delta = left[:, :, None] * right[:, None, :]
    return x[:, :3, None, None] * delta[:3], (
        x[:, 3:] @ delta[3:].reshape(8, 6)
    ).reshape(-1, 1, 3, 2)


def store(mem, x, t):
    return mem.previous.state + torch.cat(update(x, t), 1)


def predict(ctx, x, t, key):
    if key == "linear":
        return (x @ t[:22].view(11, 2) + t[-2:]).sigmoid()
    if key == "nonlinear":
        return b.head((x @ t[:88].view(11, 8) + t[88:96]).tanh(), t)
    net, mem = ctx
    if key in ("exact", "output"):
        raw = mem.offset + (mem.previous.state * mem.direction[..., None]).sum(-2)
        if key == "output":
            return b.head(g.end(net, mem, raw) + (x @ t[:88].view(11, 8)).tanh(), t)
        left, right = factors(t)
        coeff = x * (mem.direction[:, [0, 1, 2] + [3] * 8] * left).sum(-1)
        direct = torch.cat(
            (coeff[:, :3, None] * right[:3], (coeff[:, 3:] @ right[3:])[:, None]), 1
        )
        return b.head(g.end(net, mem, raw + direct), t)
    if key not in ("matrix", "literal"):
        raise ValueError("mode")
    return b.decode(ctx, store(mem, x, t), t, literal=key == "literal")


def train(ctx, x, y, mass, seed, key):
    rng = torch.Generator().manual_seed(seed * 100 + 11)
    t = (0.25 * torch.randn(DIMS[key], dtype=u.DT, generator=rng)).requires_grad_()
    opt = torch.optim.Adam([t], lr=0.025, foreach=False)
    for _ in range(256):
        opt.zero_grad(set_to_none=True)
        err = 0.74 + 0.24 * predict(ctx, x, t, key) - y
        loss = mass @ err.square().mean(1)
        loss.backward()
        opt.step()
    g.require(bool(t.isfinite().all()), "diverged")
    return t.detach().tolist()


def learn(seed):
    data = [sample(seed, s) for s in (0, 1)]
    y, mass, _ = zip(*(m.supervision(row) for row in data), strict=True)
    x = torch.cat([inputs(torch.arange(40), p) for p in (0, 1)])
    ctx = u.context(seed, x)
    return {
        "seed": seed,
        "counts": [v["counts"] for v in data],
        "weights": {
            k: train(ctx, x, torch.cat(y), torch.cat(mass) / 2, seed, k) for k in DIMS
        },
    }


if __name__ == "__main__":
    u.setup()
    print(json.dumps([learn(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
