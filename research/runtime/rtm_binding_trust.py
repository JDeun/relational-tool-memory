"""Conditional consistency of three possible bindings of the same cause evidence."""

import torch
from torch import nn


def split_evidence(rows, signals=None):
    if (
        rows.shape[-2:] != (2, 8)
        or not rows.is_floating_point()
        or not torch.isfinite(rows).all()
    ):
        raise ValueError("Expected finite pairs of eight-dimensional writes")
    q = rows[..., 0, 4:7]
    if (q < 0).any() or (q.sum(-1) > 1 + 1e-9).any():
        raise ValueError("Invalid cause probabilities")
    logq = q.clamp_min(1e-12).log()
    target = (logq - logq.mean(-1, keepdim=True))[..., :2]
    if signals is not None:
        if signals.shape != target.shape or not torch.isfinite(signals).all():
            raise ValueError("Expected two finite reads per hypothesis")
        target = torch.cat((target, signals.tanh()), dim=-1)
    ctx = torch.cat((rows[..., 0, 1:4], rows[..., 0, 7:], rows[..., 1, :]), dim=-1)
    return ctx, target


def scale(x):
    return x.mean(0), x.std(0, correction=0).clamp_min(1e-6)


def design(x, mu, sd, marginal):
    ones = torch.ones_like(x[..., :1])
    if marginal:
        return ones
    v = (x - mu) / sd
    return torch.cat((ones, v, v.square()), -1)


def ridge(gram, rhs, n):
    penalty = torch.eye(len(gram), device=gram.device, dtype=gram.dtype) * 0.001
    penalty[0, 0] = 0
    return torch.linalg.solve(gram / n + penalty, rhs / n)


class BindingTrust(nn.Module):
    """Learn exclusively from intact writes, then score one hypothesis at a time."""

    def __init__(self, clean, signals=None, *, marginal=False):
        super().__init__()
        if clean.ndim != 3 or len(clean) < 2:
            raise ValueError("Expected multiple training rows")
        self.marginal = marginal
        x, y = split_evidence(
            clean.detach(), None if signals is None else signals.detach()
        )
        for name, z in (("x", x), ("y", y)):
            mu, sd = scale(z)
            self.register_buffer(name + "mu", mu)
            self.register_buffer(name + "sd", sd)
        a = design(x, self.xmu, self.xsd, marginal)
        b = (y - self.ymu) / self.ysd
        w = ridge(a.T @ a, a.T @ b, len(a))
        residual = b - a @ w
        cov = residual.T @ residual / len(a)
        eye = torch.eye(len(cov), device=cov.device, dtype=cov.dtype)
        self.register_buffer("weight", w)
        self.register_buffer("precision", torch.linalg.solve(cov + 0.01 * eye, eye))

    def forward(self, rows, signals=None):
        x, y = split_evidence(rows, signals)
        if y.size(-1) != len(self.ymu):
            raise ValueError("Inconsistent number of reads")
        a = design(x, self.xmu, self.xsd, self.marginal)
        delta = (y - self.ymu) / self.ysd - a @ self.weight
        return -0.5 * ((delta @ self.precision) * delta).sum(-1)


def choose_binding(scores):
    """Return a relative rotation. Column zero is always the received binding."""
    if (
        scores.shape[-1] != 3
        or not scores.is_floating_point()
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("Expected three finite candidate scores")
    logits = scores + scores.new_tensor([0.90, 0.05, 0.05]).log()
    confidence, index = logits.softmax(-1).max(-1)
    return torch.where(confidence >= 0.9, index, 0)
