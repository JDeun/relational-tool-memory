"""R1683. Train only the active cause odds, leaving onset and return unchanged."""

import sys
from pathlib import Path

import numpy as np
import rtm_trust_cause_states_fit as paired
import torch

net, fit, seal, ARMS = paired.net, paired.fit, paired.seal, paired.ARMS
PATH = seal.root / "rtm-autoresearch-1683-conditional.npz"
TIMES = seal.root / "rtm-autoresearch-1683-times.json"


def revise(x, score):
    off = 2 * x[:, 8:].reshape(-1, 4, 2)
    active = off[:, 1:3]
    weighted = active * (0.8 * score[:, 1:3].tanh()).exp().unsqueeze(-1)
    den = weighted.sum((1, 2), keepdim=True)
    scale = active.sum((1, 2), keepdim=True) / torch.where(
        den > 0, den, torch.ones_like(den)
    )
    return torch.cat((off[:, :1], weighted * scale, off[:, 3:]), dim=1)


def conditional(out):
    m = out[:, 1:3].sum(-1)
    a = m.sum(-1)
    r = m[:, 0] / torch.where(a > 0, a, torch.ones_like(a))
    return torch.where(a > 0, r, torch.full_like(a, 0.5))


def cause_loss(out, state):
    live = state[:, 1:3].sum(1)
    return ((conditional(out) - state[:, 1]).square() * live).mean()


class Reader(net.Reader):
    revise = staticmethod(revise)
    state_loss = staticmethod(cause_loss)


if __name__ == "__main__":
    torch.set_num_threads(4)
    labels = paired.teacher()
    state = labels["state"]
    np.testing.assert_array_equal(
        state[:, 1:3].sum(-1), np.isin(labels["phase"].ravel(), [1, 2])
    )
    doc, times = fit.prepare(
        Path(sys.argv[1]),
        Reader,
        net.KINDS,
        ARMS,
        net.initial(),
        torch.from_numpy(state),
    )
    z = doc["joint"]
    np.testing.assert_allclose(z[5], z[7], atol=1e-10, rtol=0)
    for v in z:
        np.testing.assert_array_equal(v[:, [0, 3]], z[7][:, [0, 3]])
        np.testing.assert_allclose(
            v[:, 1:3].sum((1, 2)), z[7][:, 1:3].sum((1, 2)), atol=1e-10, rtol=0
        )
    fit.save(doc | labels, times, PATH, TIMES, 1683)
