"""R1702. Learn how much of the current reply to undo in conditional cause odds."""

import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import rtm_trust_cause_reply_fit as old
import torch

trial, seal, net, ARMS = old.trial, old.seal, old.net, old.ARMS
PATH = seal.root / "rtm-autoresearch-1702-discount.npz"
TIMES = seal.root / "rtm-autoresearch-1702-times.json"


def revise(x, score):
    before, off = (2 * x).reshape(-1, 2, 4, 2).unbind(dim=1)
    current = off[:, 1:3]
    weights = current.sum(-1)
    total = weights.sum(-1)
    c = trial.conditional(off)
    d = c - trial.conditional(before)
    live = (
        (weights > 0).all(-1)
        & (before[:, 1:3].sum((1, 2)) > 0)
        & (d.abs() > old.last.EPS)
    )
    raw = (-d.sign() * (score[:, 1] - score[:, 2])).tanh()
    # Use the right derivative at the initial zero score.
    w = torch.where(raw >= 0, raw, 0.0)
    # Redistribute the existing mass only, retaining both conditional outcomes.
    amount = torch.where(live, w * d * total, 0.0)
    change = torch.stack([-amount, amount], 1)
    safe = torch.where(weights > 0, weights, 1.0)
    active = current * ((weights + change).clamp_min(0) / safe).unsqueeze(-1)
    active = torch.where((weights > 0).unsqueeze(-1), active, current)
    return torch.cat((off[:, :1], active, off[:, 3:]), 1)


class Reader(trial.Reader):
    revise = staticmethod(revise)
    gradients: ClassVar[dict[str, float]] = {}

    def score(self, z, kind):
        if torch.is_grad_enabled() and z.requires_grad and kind not in self.gradients:

            def record(grad):
                value = grad[..., 1].norm().item()
                assert np.isfinite(value) and value > 0
                self.gradients[kind] = value

            z.register_hook(record)
        return super().score(z, kind)


def fractions(z):
    with np.load(old.last.PATH, allow_pickle=False) as f:
        d = f["delta"]
    c = old.last.factor(z[-1])[1]
    w = []
    for v in z:
        move = c - old.last.factor(v)[1]
        a = np.divide(
            move, d, out=np.zeros_like(move), where=abs(d) > old.last.EPS
        ).clip(0, 1)
        np.testing.assert_allclose(a * d, move, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            v[:, 1:3].sum((1, 2)), z[-1, :, 1:3].sum((1, 2)), atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(v[:, [0, 3]], z[-1][:, [0, 3]])
        w.append(a)
    return np.stack(w)


if __name__ == "__main__":
    torch.set_num_threads(4)
    labels = trial.paired.teacher()
    doc, times = trial.fit.prepare(
        Path(sys.argv[1]),
        Reader,
        net.KINDS,
        ARMS,
        net.initial(),
        torch.from_numpy(labels["state"]),
        transform=old.transform,
    )
    z = doc["joint"]
    np.testing.assert_array_equal(z[5], z[-1])
    doc.update(
        trainingReplies=np.array(old.TRAIN),
        heldReplies=np.array(old.data.HELD),
        discount=fractions(z),
        firstGrad=np.array([Reader.gradients[k] for k in net.KINDS]),
    )
    trial.fit.save(doc | labels, times, PATH, TIMES, 1702)
