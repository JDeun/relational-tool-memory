"""R4309-4313. Learn suppression with an explicit release on contradictory evidence."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_trace_mixture as mixture
import torch

dual = mixture.dual
REGISTER = "497cbc4d2981f7efc611e9ed150730d17a3396fc"


def output(seed):
    return (
        dual.train.ROOT
        / f"rtm-autoresearch-{4309 + dual.train.SEEDS.index(seed)}-release.npz"
    )


def material():
    (x, keep, b, c), locks, doc = mixture.prepare()
    # The second rate is identically one. Preserve both mixed terms.
    linear = b[..., 0] - c[..., 0, 1] - c[..., 1, 0]
    mass = c[..., 0, 0]
    const = c[..., 1, 1] - b[..., 1]
    assert not linear[~keep].any() and not mass[~keep].any() and mass.min() >= 0
    z = torch.tensor(
        np.random.default_rng(430901).normal(size=linear.shape), requires_grad=True
    )
    r = mixture.base.ratio(z)
    full = mixture.packed(b, c, torch.stack([r, torch.ones_like(r)], -1))
    compact = (mass * r.square() - linear * r + const).sum()
    g = torch.autograd.grad(full, z, retain_graph=True)[0]
    h = torch.autograd.grad(compact, z)[0]
    torch.testing.assert_close(full, compact, atol=1e-12, rtol=0)
    torch.testing.assert_close(g, h, atol=1e-14, rtol=0)
    assert g.abs().max() > 0
    check = [float((full - compact).detach().abs()), float((g - h).abs().max())]
    return ((x, keep, linear.contiguous(), mass.contiguous()), locks, doc), check


def prepare():
    return material()[0]


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "--check":
        print("packed loss and gradients", material()[1])
    else:
        with (
            patch.object(dual, "prepare", prepare),
            patch.object(dual, "output", output),
            patch.object(dual.fit, "ratio", mixture.base.ratio),
        ):
            dual.run(sys.argv[1])
