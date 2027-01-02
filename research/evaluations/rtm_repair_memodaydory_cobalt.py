"""COBALT. Fit intervention locations on new auxiliary observations only."""

import json

import rtm_repair_memodaydory_granite as g
import torch
from rtm_repair_memodaydory_granite import f

SEEDS = (1692101, 1692102, 1692103)
OTHERS = ("linear", "nonlinear", "matrix")


def init(seed, site):
    if site == "output":
        rng = torch.Generator().manual_seed(seed * 100 + 11)
        return 0.25 * torch.randn(106, dtype=f.u.DT, generator=rng)
    if site not in g.SITES:
        raise ValueError("unknown site")
    rng = torch.Generator().manual_seed(seed * 100 + 29)
    return torch.cat(
        [
            0.025 * torch.randn(22, dtype=f.u.DT, generator=rng),
            0.25 * torch.randn(18, dtype=f.u.DT, generator=rng),
        ]
    )


def output(h, x, t):
    return f.j.head(h + (x @ t[:88].reshape(11, 8)).tanh(), t)


def read(a, site, x, t, kind="direct", mode="normal"):
    mask = torch.ones(len(x), dtype=torch.bool)
    if mode == "remove":
        mask.zero_()
    elif mode == "reverse":
        x = -x
    elif mode != "normal":
        raise ValueError("unknown control")
    return g.run(a, site, mask, lambda i: f.effects(x[i], t), kind)


def fit(a, x, y, mass, seed, site):
    t = init(seed, site).requires_grad_()
    opt = torch.optim.Adam([t], lr=0.025, foreach=False)
    if site == "output":
        plain = g.run(a, 4, torch.zeros(len(x), dtype=torch.bool), None).hidden
    for _ in range(256):
        opt.zero_grad(set_to_none=True)
        if site == "output":
            prediction = output(plain, x, t)
        else:
            prediction = f.j.head(read(a, site, x, t).hidden, t)
        loss = mass @ (0.74 + 0.24 * prediction - y).square().mean(1)
        loss.backward()
        opt.step()
    f.g.require(bool(t.isfinite().all()), "nonfinite weights")
    return t.detach().tolist()


def train(seed):
    data = [f.r.sample(seed, k) for k in (0, 1)]
    target, mass, _ = zip(*(f.r.m.supervision(row) for row in data), strict=True)
    a = g.prepare(seed)
    x = f.j.features(torch.arange(80))
    args = x, torch.cat(target), torch.cat(mass) / 2, seed
    weights = {f"site{h}": fit(a, *args, h) for h in g.SITES}
    weights["output"] = fit(a, *args, "output")
    for key in OTHERS:
        weights[key] = f.r.train((a.ctx.net, a.ctx.mem), *args, key)
    return {"seed": seed, "counts": [v["counts"] for v in data], "weights": weights}


if __name__ == "__main__":
    f.u.setup()
    print(json.dumps([train(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
