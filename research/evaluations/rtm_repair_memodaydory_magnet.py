"""MAGNET. Predict how one controlled verification changes future decisions."""

import json

import rtm_repair_memodaydory_cygnus as b
import torch
from rtm_repair_memodaydory_cygnus import az, g, k, y

PARITY = (-1, 1, -1, 1, -1, 1, -1, 1, -1)
ARMS = ("matrix", "static", "nonlinear", "output")


def seed_for(env, initial):
    return 1632000 + 10 * env + initial


def cross(m, r):
    return torch.cat([m, r[:, None], m * r[:, None]], 1)


def verify(grid, n, rng):
    # Under do(p=1/2), each instrument receives a new polarity.
    noise, _, sigma = grid.unbind(1)
    u = torch.rand(len(grid), n, 3, dtype=g.DT, generator=rng)
    h = u[..., 0] < (1 - sigma[:, None]) / 2
    x = u[..., 1] < 0.5
    z = x ^ h ^ (u[..., 2] < noise[:, None])
    return x.long(), z.long()


def training(env, seed):
    rng = torch.Generator().manual_seed(seed * 100 + 11)
    grid = b.sources(env)[torch.randint(42, (512,), generator=rng)]
    history = k.counts(y.log(grid, 8, rng))
    future = y.empirical(k.counts(y.log(grid, 128, rng)))
    x, z = verify(grid, 128, rng)
    observed = (1 - 2 * (x ^ z)).double().mean(1)
    return history, cross(future, observed)


def design(freq, key):
    if key == "four":
        return y.empirical(freq)
    x = freq / 8
    if key == "six":
        return x
    if key != "quadratic":
        raise ValueError("features")
    i, j = torch.triu_indices(6, 6)
    return torch.cat((x, x[:, i] * x[:, j]), 1)


def ridge(freq, labels, key):
    x = design(torch.cat([freq, b.reflect(freq)]), key)
    values = torch.cat((labels, labels * labels.new_tensor(PARITY)))
    u = x - x.mean(0)
    w = torch.linalg.solve(
        u.T @ u + 0.25 * torch.eye(u.size(1), dtype=g.DT),
        u.T @ (values - values.mean(0)),
    )
    return torch.cat((w, (values.mean(0) - x.mean(0) @ w)[None]))


def orient(freq):
    x, s = b.orient(freq)
    return x, torch.cat((s, s[:, :1], s[:, [1, 0, 1, 0]]), 1)


def forward(inputs, theta, key):
    net, mem, cal, _ = inputs
    out = az.read(net, mem, cal, theta, key)
    v = torch.cat(
        (out.second, out.route[:, None], torch.ones_like(out.route[:, None])), 1
    )
    return v @ theta[76:].view(10, 9)


@torch.enable_grad()
def fit(inputs, labels, key):
    theta = (0.12 * torch.arange(1, 167, dtype=g.DT).square().sin()).requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.025, foreach=False)
    for _ in range(96):
        opt.zero_grad(set_to_none=True)
        pred = forward(inputs, theta, key)
        loss = (pred - 4 * labels).square().mean()
        loss.backward()
        opt.step()
    g.require(bool(theta.isfinite().all()), "training divergence")
    return theta.detach().tolist()


def train(env, initial):
    seed = seed_for(env, initial)
    freq, target = training(env, seed)
    base = {key: ridge(freq, target, key) for key in ("four", "six", "quadratic")}
    z, signs = orient(freq)
    inputs = b.inputs(g.network(seed), z)
    residual = signs * target - y.apply(z / 8, base["six"])
    return {
        "env": env,
        "initial": initial,
        "seed": seed,
        "weights": {
            **{key: w.tolist() for key, w in base.items()},
            **{k: fit(inputs, residual, k) for k in ARMS},
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {seed_for(e, i): train(e, i) for e in b.FOLDS for i in (1, 2)},
            sort_keys=True,
            allow_nan=False,
        )
    )
