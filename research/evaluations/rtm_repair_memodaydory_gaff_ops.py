"""Signed operator probes and rank-one edits. No panel identifiers are inputs."""

from dataclasses import dataclass

import torch


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def ridge(x, y):
    """0.1 ridge in the smaller of the two spaces."""
    n, d = x.shape
    if n > d:
        return torch.linalg.solve(x.T @ x + 0.1 * torch.eye(d, dtype=x.dtype), x.T @ y)
    return x.T @ torch.linalg.solve(x @ x.T + 0.1 * torch.eye(n, dtype=x.dtype), y)


@dataclass
class Weights:
    body: torch.Tensor
    negate: torch.Tensor
    correct: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor


def learn(x, y, unique):
    """The index lists are training-only deduplications of each fragment."""
    if x.ndim != 3 or x.shape[1] != 3 or y.shape != (len(x), 6) or len(unique) != 3:
        raise ValueError("Expected three fragments and six signed observations")
    v, n, c = unique
    w = unit(x)
    return Weights(
        ridge(w[v, 0], y[v, 0]),
        ridge(w[n, 1], y[n, 1:3]),
        ridge(w[c, 2], y[c, 3:5]),
        w[v, 0].mean(0),
        x[v, 0].norm(dim=-1).mean(),
    )


@dataclass
class Operator:
    slope: torch.Tensor
    offset: torch.Tensor
    constant: torch.Tensor


def operator(probes, hard=False):
    y = probes.clamp(-1, 1)
    if hard:
        y = 2.0 * (y > 0).to(y) - 1.0
    a, b = y.unbind(-1)
    const = ((a >= 0.5) & (b >= 0.5)) | ((a <= -0.5) & (b <= -0.5))
    return Operator(torch.where(const, 0.0, (b - a) / 2), (b + a) / 2, const)


def probes(x, w, hard=False):
    z = unit(x)
    score = (z[:, 0] @ w.body).clamp(-1, 1)
    if hard:
        score = 2.0 * (score > 0).to(score) - 1.0
    return (
        score,
        operator(z[:, 1] @ w.negate, hard),
        operator(z[:, 2] @ w.correct, hard),
    )


def compose(s, n, c):
    return c.slope * (n.slope * s + n.offset) + c.offset


def move(x, new_score, w):
    length = w.square().sum()
    if float(length) <= 1e-20:
        raise ArithmeticError("No body axis")
    return x + (new_score - x @ w)[:, None] * w[None, :] / length


@dataclass
class State:
    value: torch.Tensor
    length: torch.Tensor

    def positions(self):
        return (self.value * self.length[:, None]).reshape(len(self.value), 2, -1)


def apply(state, op, w):
    base = torch.where(op.constant[:, None], w.center, state.value)
    length = torch.where(op.constant, w.scale, state.length)
    desired = op.slope * (base @ w.body).clamp(-1, 1) + op.offset
    return State(move(base, desired, w.body), length)


def start(x):
    return State(unit(x), x.norm(dim=-1))


def product(train, test, target):
    train, test = unit(train), unit(test)

    def gram(a):
        return torch.prod((1 + torch.einsum("nkd,mkd->nmk", a, train)) / 2, dim=-1)

    alpha = torch.linalg.solve(
        gram(train) + 0.1 * torch.eye(len(train), dtype=train.dtype), target
    )
    return gram(test) @ alpha
