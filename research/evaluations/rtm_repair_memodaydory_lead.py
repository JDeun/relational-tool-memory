"""LEAD. Train predictors, a cheap routing table and independent cue calibration."""

import json

import rtm_repair_memodaydory_cobalt as c
import torch

SEEDS = (1702101, 1702102, 1702103)
N = 8192


def units(x, k):
    return (x.clamp(0, 1) * k).round().long().tolist()


def calibrate(seed):
    gen = torch.Generator().manual_seed(seed * 100 + 73)
    u = torch.rand(N, 8, generator=gen, dtype=c.f.u.DT)
    need, world = u[:, 0] < 0.5, u[:, 1] < 0.5
    bit = need ^ world
    clean = torch.stack([bit, bit, ~bit], 1)
    cues = clean ^ (u[:, 2:5] < u.new_tensor([1 / 8, 1 / 4, 1 / 32]))
    first = ~world ^ (u[:, 5] < 0.125)
    second = torch.where(u[:, 6] < 0.5, first, ~world ^ (u[:, 7] < 0.125))
    errors = (cues != clean).double().mean(0)
    response = (first == world).double().mean()
    disagree = (first != second).double().mean()
    if not 0 < response < 1:
        raise ArithmeticError("no variation")
    copy = 1 - disagree / (2 * response * (1 - response))
    return units(torch.cat([errors, torch.stack([response, copy])]), 1024), int(
        (first != second).sum()
    )


def train(seed):
    data = [c.f.r.sample(seed, k) for k in (0, 1)]
    target, mass, tables = zip(*(c.f.r.m.supervision(row) for row in data), strict=True)
    a = c.g.prepare(seed)
    x = c.f.j.features(torch.arange(80))
    args = x, torch.cat(target), torch.cat(mass) / 2, seed
    weights = {f"site{h}": c.fit(a, *args, h) for h in c.g.SITES}
    weights["output"] = c.fit(a, *args, "output")
    for key in c.OTHERS:
        weights[key] = c.f.r.train((a.ctx.net, a.ctx.mem), *args, key)
    rates, d = calibrate(seed)
    return {
        "seed": seed,
        "training": data,
        "weights": weights,
        "m": units(torch.cat(tables), 64),
        "rates": rates,
        "different": d,
    }


if __name__ == "__main__":
    c.f.u.setup()
    print(json.dumps([train(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
