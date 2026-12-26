"""R4245-4249. Fall back towards the initial forecast only with negative evidence."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_direction_reader as prior
import torch

dual = prior.dual
REGISTER = "3744bf7b11ca85a09d161b6239fac2d61f590838"


def output(seed):
    return (
        dual.train.ROOT
        / f"rtm-autoresearch-{4245 + dual.train.SEEDS.index(seed)}-retreat.npz"
    )


def ratio(z):
    return 1 + torch.where(z <= 0, z.tanh(), torch.zeros_like(z))


def check():
    batch, _, features = prior.prepare()
    assert len(features["x"]) == 6971
    x, keep, b, c = batch
    assert x[keep].reshape(-1, 2, 8).shape == (32742, 2, 8)
    z = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64, requires_grad=True)
    r = ratio(z)
    grad = torch.autograd.grad(r.sum(), z)[0]
    assert (
        (r > 0).all()
        and r[0] < 1
        and r[1] == r[2] == 1
        and grad[1] == 1
        and grad[2] == 0
    )
    probe = torch.randn(
        b.shape,
        dtype=b.dtype,
        generator=torch.Generator().manual_seed(424501),
        requires_grad=True,
    )
    s = ratio(probe)
    direct = (c * s.square() - b * s).sum()
    diff = probe.tanh().clamp_max(0)
    expanded = (c - b + (2 * c - b) * diff + c * diff.square()).sum()
    torch.testing.assert_close(direct, expanded, atol=1e-12, rtol=0)
    g = torch.autograd.grad(direct, probe)[0]
    h = torch.autograd.grad(expanded, probe)[0]
    torch.testing.assert_close(g, h, atol=1e-14, rtol=0)
    print(
        "equivalent Brier and gradient",
        float((direct - expanded).detach().abs()),
        float(np.max(abs((g - h).numpy()))),
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "--check":
        check()
    else:
        with (
            patch.object(dual, "prepare", prior.prepare),
            patch.object(dual, "output", output),
            patch.object(dual.fit, "ratio", ratio),
        ):
            dual.run(sys.argv[1])
