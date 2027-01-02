"""CANVAS. A verified polarity sets the direction of an internal relation write."""

import json

import rtm_repair_memodaydory_magnet as m
import torch
from rtm_repair_memodaydory_magnet import az, b, g, k, y


def seed_for(env, i):
    return 1633000 + 10 * env + i


def align(freq, target, d):
    """Two views, weighted by observations on independent instruments."""
    reverse = target.new_tensor([-1, 1, -1, 1])
    return (
        torch.cat((freq, b.reflect(freq))),
        torch.cat((target, target * reverse)),
        torch.cat((1 + d, 1 - d)) / 2,
    )


def data(env, seed):
    rng = torch.Generator().manual_seed(seed * 100 + 11)
    grid = b.sources(env)[torch.randint(42, (512,), generator=rng)]
    freq = k.counts(y.log(grid, 8, rng))
    target = y.empirical(k.counts(y.log(grid, 128, rng)))
    x, z = m.verify(grid, 128, rng)
    d = (1 - 2 * (x ^ z)).double().mean(1)
    return align(freq, target, d)


def ridge(x, labels, mass):
    w = mass[:, None]
    mu = (x * w).sum(0) / w.sum()
    mean = (labels * w).sum(0) / w.sum()
    u = x - mu
    weight = torch.linalg.solve(
        u.T @ (u * w) + 0.125 * torch.eye(x.size(1), dtype=g.DT),
        u.T @ ((labels - mean) * w),
    )
    return torch.cat((weight, (mean - mu @ weight)[None]))


@torch.enable_grad()
def fit(inputs, labels, mass, key):
    theta = (0.12 * torch.arange(1, 117, dtype=g.DT).square().sin()).requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.025, foreach=False)
    for _ in range(96):
        opt.zero_grad(set_to_none=True)
        diff = az.contrasts(*inputs, theta, key).flatten(1) - 4 * labels
        loss = mass @ diff.square().mean(1) / mass.sum()
        loss.backward()
        opt.step()
    g.require(bool(theta.isfinite().all()), "instability")
    return theta.detach().tolist()


def train(env, i):
    seed = seed_for(env, i)
    freq, labels, mass = data(env, seed)
    inputs = b.inputs(g.network(seed), freq)
    base = {
        key: ridge(m.design(freq, key), labels, mass) for key in ("six", "quadratic")
    }
    residual = labels - y.apply(freq / 8, base["six"])
    return {
        "seed": seed,
        "env": env,
        "initial": i,
        "weights": {
            **{k: v.tolist() for k, v in base.items()},
            **{key: fit(inputs, residual, mass, key) for key in m.ARMS},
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
