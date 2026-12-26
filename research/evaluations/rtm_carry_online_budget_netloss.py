"""R3409–3415. Charge downside once per history and schedule, after integrating paths."""

import sys
from pathlib import Path
from unittest.mock import patch

import rtm_carry_online_budget_downside as training
import torch


def output(seed, folder=training.data.root):
    return folder / f"rtm-autoresearch-{3411 + training.SEEDS.index(seed)}-netloss.npz"


def loss(alpha, p, delta, y, weight, penalty):
    diff = (p + alpha[..., None] * delta - y).square() - (p - y).square()
    net = (weight * diff.sum(-1)).sum(-1)
    return (net + penalty * net.relu()).mean()


def contracts():
    # Same two changes as R3392. The net is +.02 and d(net)/da = .04.
    delta = torch.tensor([[[0.1, -0.1]]], dtype=torch.float64)
    p = torch.full_like(delta, 0.5)
    y = torch.ones_like(p)
    weight = torch.ones_like(p[..., 0])
    alpha = torch.ones_like(weight, requires_grad=True)
    val = loss(alpha, p, delta, y, weight, 1.0)
    assert abs(val.item() - 0.04) < 1e-15
    assert abs(torch.autograd.grad(val, alpha)[0].item() - 0.08) < 1e-15
    assert abs(training.loss(alpha, p, delta, y, weight, 1.0).item() - 0.13) < 1e-15
    # Split requests across paths and histories. Only paths may offset one another.
    for shape, w, expect in [
        ((1, 2, 1), [[0.5, 0.5]], 0.02),
        ((2, 1, 1), [[0.5], [0.5]], 0.0325),
        ((1, 2, 1), [[1.0, 0.0]], -0.09),
    ]:
        weights = torch.tensor(w, dtype=p.dtype)
        got = loss(
            torch.ones_like(weights),
            p.reshape(shape),
            delta.reshape(shape),
            y.reshape(shape),
            weights,
            1.0,
        )
        assert abs(got.item() - expect) < 1e-15


def run(model, folder):
    contracts()
    with patch.object(training, "output", output), patch.object(training, "loss", loss):
        training.run(model, folder)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]) if len(sys.argv) > 2 else training.data.root,
    )
