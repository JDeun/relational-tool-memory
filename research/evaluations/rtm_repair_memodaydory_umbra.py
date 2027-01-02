"""UMBRA. Infer current reliability from secondary checks without cause labels."""

import json

import rtm_repair_memodaydory_galleon as g
import torch
from rtm_repair_memodaydory_zenith import RATES

SEEDS = (1653101, 1653102, 1653103)
MODELS = {"linear": 9, "quadratic": 37, "nonlinear": 81, "matrix": 69, "output": 81}
MODES = ("exact", "literal", "remove", "reverse")
DT = g.DT


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def bits():
    return ((torch.arange(256)[:, None] >> torch.arange(7, -1, -1)) & 1).to(DT)


def collapse(x, aux):
    # Column zero is the oldest. Each repeated path keeps its multiplicity.
    ids = x.long() @ (2 ** torch.arange(7, -1, -1))
    counts = torch.bincount(ids, minlength=256)
    hits = torch.zeros(256, dtype=DT).scatter_add_(0, ids, aux.double().mean(1))
    return counts, hits / counts.clamp_min(1)


def sample(seed, n=8192):
    rng = torch.Generator().manual_seed(seed * 100 + 41)

    def noise(k):
        return torch.rand(n, k, dtype=DT, generator=rng)

    rate = torch.tensor(list(map(float, RATES)), dtype=DT)[
        torch.randint(len(RATES), (n,), generator=rng)
    ]
    initial = noise(1) < 0.5
    change = (noise(7) < rate[:, None]).long()
    state = (torch.cat([initial.long(), change], 1).cumsum(1) % 2).double()
    chance = 0.74 + 0.24 * state
    return collapse(noise(8) < chance, noise(8) < chance[:, -1:])


def sequence(x, theta):
    # Evidence controls both retention and innovation. Each bit reads only
    # the previous four scalars, then chooses a new map for the next step.
    w = theta[:40].reshape(2, 5, 4)
    state = x.new_zeros(len(x), 4)
    one = x.new_ones(len(x), 1)
    for bit in x.T:
        u = torch.cat((state, one), 1)
        state = torch.where(bit[:, None].bool(), u @ w[1], u @ w[0]).tanh()
    return state


def baseline(x, theta, key):
    z = 2 * x - 1
    if key == "quadratic":
        i, j = torch.triu_indices(8, 8, offset=1)
        z = torch.cat((z, z[:, i] * z[:, j]), 1)
    if key == "nonlinear":
        z = (z @ theta[:64].reshape(8, 8) + theta[64:72]).tanh()
        theta = theta[72:]
    return torch.sigmoid(z @ theta[:-1] + theta[-1])


def context(seed, x):
    net = g.network(seed)
    return net, g.memory(net, x.new_zeros(len(x), 8))


def factor(theta):
    return theta[40:52].reshape(4, 3), theta[52:60].reshape(4, 2)


def delta(state, theta):
    left, right = factor(theta)
    return state[:, :, None, None] * left[None, :, :, None] * right[None, :, None, :]


def infer(ctx, x, theta, key, trace=False):
    if key in ("linear", "quadratic", "nonlinear"):
        return baseline(x, theta, key)
    net, mem = ctx
    effect = sequence(x, theta)
    if key == "remove":
        effect = torch.zeros_like(effect)
    elif key == "reverse":
        effect = -effect
    base = mem.previous.state
    raw = mem.offset + (base * mem.direction[..., None]).sum(-2)
    if key == "output":
        features = g.end(net, mem, raw) + (effect @ theta[40:72].view(4, 8)).tanh()
    elif key == "exact":
        left, right = factor(theta)
        correction = effect * (mem.direction * left).sum(-1)
        features = g.end(net, mem, raw + correction[..., None] * right)
    elif key in ("matrix", "remove", "reverse", "literal"):
        update = delta(effect, theta)
        state = base + update
        if key == "literal":
            out = g.cache.finish(net, g.cache.Cache(mem.previous.tail, state), mem.slot)
            features = net.layer(out[:, None], 1)[:, 0]
        else:
            features = g.end(
                net, mem, mem.offset + (state * mem.direction[..., None]).sum(-2)
            )
    else:
        raise ValueError(key)
    belief = torch.sigmoid(features @ theta[-9:-1] + theta[-1])
    if trace:
        if key not in ("matrix", "literal", "reverse", "remove"):
            raise ValueError("requires materialized write")
        return update, state, features, belief
    return belief


def fit(ctx, x, counts, target, key, seed):
    rng = torch.Generator().manual_seed(100 * seed + 42)
    theta = (0.25 * torch.randn(MODELS[key], dtype=DT, generator=rng)).requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.025, foreach=False)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        prob = 0.74 + 0.24 * infer(ctx, x, theta, key)
        loss = counts.double() @ (prob - target).square() / counts.sum()
        loss.backward()
        opt.step()
    g.require(bool(torch.isfinite(theta).all()), "nonfinite fit")
    return theta.detach().tolist()


def train(seed):
    counts, target = sample(seed)
    x = bits()
    ctx = context(seed, x)
    return {
        "seed": seed,
        "count": int(counts.sum()),
        "distinct": int((counts > 0).sum()),
        "weights": {key: fit(ctx, x, counts, target, key, seed) for key in MODELS},
    }


if __name__ == "__main__":
    setup()
    print(json.dumps([train(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
