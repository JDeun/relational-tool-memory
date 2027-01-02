"""Matched CPU training for internal and direct two-channel memory readers."""

from math import sqrt

import numpy as np
import torch
from torch.nn import functional as F


def encode(theta, x):
    """Scale individual and relation features with the 42-parameter risk gate."""
    if theta.shape != (42,) or x.ndim < 1 or x.shape[-1] != 4:
        raise ValueError("Expected a flat 42-parameter gate and four features")
    w1, b1, w2, b2 = theta.split((16, 8, 16, 2))
    risk = torch.stack((1 - 2 * x[..., 2], 4 * x[..., 3]), dim=-1)
    hidden = torch.tanh(F.linear(risk, w1.view(8, 2), b1))
    weights = torch.tanh(F.linear(hidden, w2.view(2, 8), b2))
    return x[..., :2] * weights


def _initialize(generator):
    # Match the default torch Linear fan-in bounds without changing global RNG.
    def layer(n, fan_in):
        bound = 1 / sqrt(fan_in)
        return torch.empty(n, dtype=torch.float32, device="cpu").uniform_(
            -bound, bound, generator=generator
        )

    return torch.cat((layer(16, 2), layer(8, 2), layer(16, 8), layer(2, 8)))


def _validate(x, row, y):
    for t, shape, dtype in (
        (x, (2048, 4), torch.float32),
        (row, (2048,), torch.int64),
        (y, (2048,), torch.float32),
    ):
        if (
            not isinstance(t, torch.Tensor)
            or t.shape != shape
            or t.dtype != dtype
            or t.device.type != "cpu"
            or not torch.isfinite(t).all()
        ):
            raise ValueError("Expected 2,048 finite CPU features, row IDs and labels")
    if (
        (row < 0).any()
        or (row >= 24).any()
        or ((y != 0) & (y != 1)).any()
        or (x[:, :2].abs() > 1).any()
        or (x[:, 2:] < 0).any()
        or (x[:, 2] > 1).any()
        or (x[:, 3] > 0.5).any()
    ):
        raise ValueError("Invalid prompt, binary target, memory feature or risk")


def fit(predict, x, row, y, seed):
    """Train both arms on identical samples, differentiating only the gate."""
    _validate(x, row, y)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    initial = _initialize(generator)
    batch = torch.randint(2048, (160, 256), generator=generator, device="cpu")
    loss_log = np.empty((2, 160), dtype=np.float64)
    result = {"batch": batch.numpy(), "loss": loss_log}
    for arm, name in enumerate(("internal", "direct")):
        theta = initial.clone().requires_grad_()
        optimizer = torch.optim.Adam([theta], lr=0.02)
        for step, indices in enumerate(batch):
            optimizer.zero_grad(set_to_none=True)
            scaled = encode(theta, x[indices])
            logits = predict(row[indices], scaled) if arm == 0 else 4 * scaled.sum(-1)
            if (
                logits.shape != (256,)
                or not logits.requires_grad
                or not torch.isfinite(logits).all()
            ):
                raise ValueError("Expected 256 finite differentiable logits")
            loss = F.binary_cross_entropy_with_logits(logits, y[indices].to(logits))
            (theta.grad,) = torch.autograd.grad(loss, theta)
            if not torch.isfinite(theta.grad).all() or not torch.isfinite(loss):
                raise ValueError("Nonfinite gate gradient or training loss")
            optimizer.step()
            loss_log[arm, step] = loss.item()
        result[name] = theta.detach().numpy().copy()
    return result
