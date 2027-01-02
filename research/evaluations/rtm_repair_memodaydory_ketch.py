"""KETCH. Learn conditional reversal from the association of two verified events."""

import json

import rtm_repair_memodaydory_steerage as s
import torch
from rtm_repair_memodaydory_steerage import g, require

SEEDS = range(1610301, 1610305)
P = torch.tensor([1 / 8, 0.5, 7 / 8], dtype=g.DT)
D = torch.tensor([1.0, -2.0, 1.0], dtype=g.DT)
GRID = torch.tensor([-1.0, 0.0, 1.0], dtype=g.DT)


def hazards(t):
    return 0.5 + t[:, None] * D / 4


def laws(t):
    equal = P**2 + (1 - P) ** 2
    a = torch.stack([1 - equal, equal], 1)
    h = hazards(t)
    high = (1 - h) / 64 + h * 49 / 64
    low = h / 64 + (1 - h) * 49 / 64
    b = torch.stack([low, torch.full_like(h, 14 / 64), high], 2)
    return (a.T @ b / 3).flatten(1)


def hidden(t, n, rng):
    cell = torch.randint(0, 3, (len(t), n), generator=rng)
    flip = torch.rand(len(t), n, dtype=g.DT, generator=rng) < hazards(t).gather(1, cell)
    return P[cell], flip


def log(t, n, rng):
    prob, flip = hidden(t, n, rng)
    noise = torch.rand(len(t), n, 2, 2, dtype=g.DT, generator=rng)
    actual = noise[:, :, 0] < prob[:, :, None]
    error = (noise[:, :, 1] < 0.125) ^ flip[:, :, None]
    return torch.stack([actual, actual ^ error], 2).long()


def data(seed, train):
    rng = torch.Generator().manual_seed(seed * 100 + (11 if train else 21))
    t = GRID[torch.randint(0, 3, (512,), generator=rng)]
    return t, log(t, 8, rng)


def categories(history):
    a, z = history.unbind(2)
    return (a[:, :, 0] == a[:, :, 1]).long(), (a ^ z).sum(2)


def counts(history):
    same, errors = categories(history)
    code = same * 3 + errors
    return torch.zeros(len(history), 6, dtype=g.DT).scatter_add_(
        1, code, torch.ones_like(code, dtype=g.DT)
    )


def posterior(freq):
    return (freq @ laws(GRID).log().T).softmax(1) @ GRID


def features(freq):
    y = freq / freq.sum(1, keepdim=True)
    a = y[:, 3:].sum(1) * 2 - 1
    b = y[:, 2] + y[:, 5] - y[:, 0] - y[:, 3]
    context = torch.stack([a, b, a * b, torch.ones_like(a)], 1)
    return torch.cat([context[:, :2], y * 3 - 0.5], 1), context


def expand(theta):
    return torch.cat([theta[:76], theta.new_zeros(96), theta[76:]])


def predict(net, mem, cal, theta, key):
    return 2 * s.predict(net, mem, cal, expand(theta), key).hazard - 1


def linear(freq, theta):
    return ((freq / freq.sum(1, keepdim=True)) @ theta).tanh()


@torch.enable_grad()
def fit(net, mem, cal, freq, labels, key):
    theta = (
        (0.12 * torch.arange(1, 87, dtype=g.DT).square().sin())
        if key != "linear"
        else torch.zeros(6, dtype=g.DT)
    )
    theta.requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.025, foreach=False)
    for _ in range(96):
        opt.zero_grad(set_to_none=True)
        estimate = (
            linear(freq, theta)
            if key == "linear"
            else predict(net, mem, cal, theta, key)
        )
        loss = -(labels * laws(estimate).log()).sum(-1).mean()
        loss.backward()
        opt.step()
    require(bool(theta.isfinite().all()), "Instability")
    return theta.detach().tolist()


def train(seed):
    net = g.network(seed)
    t, history = data(seed, True)
    freq = counts(history)
    x, cal = features(freq)
    mem = g.memory(net, x)
    labels = counts(log(t, 256, torch.Generator().manual_seed(seed * 100 + 12))) / 256
    return {key: fit(net, mem, cal, freq, labels, key) for key in (*s.TRAIN, "linear")}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({i: train(i) for i in SEEDS}, sort_keys=True, allow_nan=False))
