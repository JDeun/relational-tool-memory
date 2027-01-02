"""GYRO. Learn moment corrections across latent tool and noise mixtures."""

import json
from itertools import product

import rtm_repair_memodaydory_azimuth as az
import torch
from rtm_repair_memodaydory_azimuth import g, k, require

SEEDS = range(1620201, 1620205)
NOISE = (0, 1 / 16, 1 / 8, 1 / 4, 3 / 8)
EDGE = (1 / 3, 2 / 3, 5 / 6)
GRID = torch.tensor(list(product(NOISE, EDGE, (-1, 0, 1))), dtype=g.DT)
KEYS = ("matrix", "static", "nonlinear", "output")


def moments(grid):
    noise, edge, t = grid.unbind(1)
    r = 1 - 2 * noise
    return torch.stack(
        (
            -9 / 32 * edge * t * r,
            9 / 16 * edge * r.square(),
            (1 - 1.5 * edge) * t * r,
            r.square(),
        ),
        1,
    )


def table(grid):
    noise, edge, t = grid.unbind(1)
    prior = torch.stack((edge / 2, 1 - edge, edge / 2), 1)
    equal = k.P**2 + (1 - k.P) ** 2
    same = torch.stack([1 - equal, equal], 1)
    h = k.hazards(t)
    e = noise[:, None]
    p0 = (1 - h) * (1 - e) ** 2 + h * e**2
    p2 = h * (1 - e) ** 2 + (1 - h) * e**2
    emission = torch.stack((p0, (2 * e * (1 - e)).expand_as(h), p2), 2)
    return (same.T @ (prior[:, :, None] * emission)).flatten(1)


def posterior(freq, grid=GRID):
    law = table(grid)
    ll = law.log().masked_fill(law == 0, -1e6)
    return (freq @ ll.T).softmax(1) @ moments(grid)


def hidden(grid, n, rng):
    noise, edge, t = grid.unbind(1)
    u = torch.rand(len(grid), n, 2, dtype=g.DT, generator=rng)
    cell = (u[:, :, 0] >= edge[:, None] / 2).long() + (
        u[:, :, 0] >= 1 - edge[:, None] / 2
    ).long()
    flip = u[:, :, 1] < k.hazards(t).gather(1, cell)
    return k.P[cell], flip, noise[:, None]


def log(grid, n, rng):
    p, h, e = hidden(grid, n, rng)
    u = torch.rand(len(grid), n, 2, 2, dtype=g.DT, generator=rng)
    f = u[:, :, 0] < p[:, :, None]
    err = (u[:, :, 1] < e[:, :, None]) ^ h[:, :, None]
    return torch.stack((f, f ^ err), 2).long()


def sample(seed, train):
    rng = torch.Generator().manual_seed(seed * 100 + (11 if train else 21))
    idx = torch.randint(len(GRID), (512,), generator=rng)
    return idx, log(GRID[idx], 8, rng)


def empirical(freq):
    # For one tool: X1 X2 = +/-1, (R1+R2)/2=1-m, R1 R2=(-1)^m.
    a = freq.new_tensor([-1, -1, -1, 1, 1, 1])
    b = freq.new_tensor([1, 0, -1, 1, 0, -1])
    c = 2 * b.square() - 1
    return freq @ torch.stack((a * b, a * c, b, c), 1) / freq.sum(1, keepdim=True)


def ridge(x, y):
    xc = x - x.mean(0)
    weight = torch.linalg.solve(
        xc.T @ xc + 0.125 * torch.eye(x.size(1), dtype=g.DT), xc.T @ (y - y.mean(0))
    )
    return torch.cat((weight, (y.mean(0) - x.mean(0) @ weight)[None]), 0)


def apply(x, weight):
    return x @ weight[:-1] + weight[-1]


@torch.enable_grad()
def fit(inputs, target, key):
    theta = (0.12 * torch.arange(1, 117, dtype=g.DT).square().sin()).requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.025, foreach=False)
    for _ in range(96):
        opt.zero_grad(set_to_none=True)
        out = az.contrasts(*inputs, theta, key).flatten(1)
        loss = (out - 4 * target).square().mean()
        loss.backward()
        opt.step()
    require(bool(theta.isfinite().all()), "Instability")
    return theta.detach().tolist()


def train(seed):
    idx, history = sample(seed, True)
    freq = k.counts(history)
    x, cal = k.features(freq)
    net = g.network(seed)
    inputs = (net, g.memory(net, x), cal, freq)
    future = log(GRID[idx], 256, torch.Generator().manual_seed(seed * 100 + 12))
    labels = empirical(k.counts(future))
    stats = empirical(freq)
    base = ridge(stats, labels)
    centered = labels - labels.mean(0)
    residual = labels - apply(stats, base)
    return {
        "mean": labels.mean(0).tolist(),
        "ridge": base.tolist(),
        "six": ridge(freq / 8, labels).tolist(),
        **{
            name + "." + key: fit(inputs, y, key)
            for name, y in (("internal", centered), ("residual", residual))
            for key in KEYS
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {seed: train(seed) for seed in SEEDS}, allow_nan=False, sort_keys=True
        )
    )
