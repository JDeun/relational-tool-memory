"""CALCIUM. Fit persistent state changes from independent odd-length event groups."""

import json
from itertools import product

import rtm_repair_memodaydory_magnesium as m
import rtm_repair_memodaydory_titanium as t
import torch

DT = t.DT
SEEDS = (1722101, 1722102, 1722103)
N = 65536
GRID = tuple(product((-3, -1, 1, 3), repeat=3))
DIM = {
    "site0": 153,
    "site2": 153,
    "site4": 153,
    "linear": 28,
    "nonlinear": 97,
    "output": 97,
}


def collapse(counts, target):
    cells = ((counts + 3) // 2) @ torch.tensor([16, 4, 1])
    n = torch.bincount(cells, minlength=64)
    v = torch.zeros(64, 4, dtype=torch.long).index_add_(0, cells, target)
    return n, v


def sample(seed, n=N):
    rng = torch.Generator().manual_seed(100 * seed + 3)

    def draw(k, p):
        return 2 * (torch.rand(n, k, generator=rng, dtype=DT) < p).long() - 1

    a, b, w = draw(3, 0.5).unbind(1)
    c = torch.stack([a, b], 1).repeat_interleave(3, dim=1) * draw(6, 5 / 6)
    c = torch.cat((c, torch.ones(n, 3, dtype=torch.long)), 1)
    u = draw(9, 0.5)
    x = u * draw(9, 7 / 8)
    y = u * c * w[:, None] * draw(9, 5 / 6)
    return collapse((x * y).reshape(n, 3, 3).sum(2), torch.stack([a, b, a * b, w], 1))


def initialize(seed, key):
    rng = torch.Generator().manual_seed(100 * seed + 7)
    return torch.randn(DIM[key], dtype=DT, generator=rng) * 0.12


def add_bias(x):
    return torch.cat((x, torch.ones_like(x[:, :1])), 1)


def head(h, v):
    return (h @ v[-9:-1] + v[-1]).tanh()


def matrix(x, v):
    return (x @ v[:144].view(6, 24)).view(-1, 4, 3, 2)


def hidden(x):
    q = torch.eye(4, dtype=DT)
    return torch.cat((x[:, None].expand(-1, 4, -1), q.expand(len(x), -1, -1)), 2)


def predict(stack, base, x, v, key):
    if key.startswith("site"):
        return head(t.read(stack, matrix(x, v), int(key[-1])), v)
    if key in ("linear", "ols"):
        z = add_bias(x) @ v.reshape(7, 4)
        return z.tanh() if key == "linear" else z.clamp(-1, 1)
    if key in ("nonlinear", "output"):
        h = (hidden(x) @ v[:80].view(10, 8) + v[80:88]).tanh()
        return head(h if key == "nonlinear" else h + base, v)
    raise ValueError(key)


def mse(y, n, v):
    return ((1 + y.square()) * n[:, None] - 2 * v * y).sum() / (4 * n.sum())


def least_squares(x, n, v):
    z = add_bias(x)
    return torch.linalg.solve(z.T @ (z * n[:, None]), z.T @ v.to(DT)).flatten()


def train(seed):
    stack = t.make(seed)
    base = t.baseline(stack)
    n, v = sample(seed)
    x = m.features(torch.tensor(GRID, dtype=DT))
    weights = {}
    loss = {}
    for key in (*DIM, "ols"):
        if key == "ols":
            w = least_squares(x, n, v)
        else:
            w = initialize(seed, key).requires_grad_()
            optimizer = torch.optim.Adam([w], lr=0.025, foreach=False)
            for _ in range(320):
                optimizer.zero_grad(set_to_none=True)
                err = mse(predict(stack, base, x, w, key), n, v)
                err.backward()
                optimizer.step()
            w = w.detach()
        score = predict(stack, base, x, w, key)
        if not torch.isfinite(score).all():
            raise ArithmeticError("invalid fit")
        weights[key] = w.tolist()
        loss[key] = float(mse(score, n, v))
    return {
        "seed": seed,
        "counts": n.tolist(),
        "sums": v.tolist(),
        "weights": weights,
        "loss": loss,
    }


if __name__ == "__main__":
    t.setup()
    print(json.dumps([train(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
