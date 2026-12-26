"""R1940. Train an internal stop-versus-wait classifier under a fixed lookup budget."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_advantage as labels
import torch

prior = labels.prior
data = prior.data
policy = prior.policy
base = prior.base
PATH = labels.PATH.with_name("rtm-autoresearch-1940-advantage-policy.npz")
TIMES = labels.PATH.with_name("rtm-autoresearch-1940-times.json")
LOCK = "f25e130f4ba99f28ef0ef42727251af392d1242dfe342d3b7ab38be866608a3c"
REFERENCE = "cda06b2a45109a4b33fd8c887cdf2faf2bbc4ec1d4004df28e5303edc7d02b35"


def targets():
    assert data.sha(labels.PATH) == LOCK
    with np.load(labels.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == prior.LOCK
        return torch.from_numpy(f["advantage"] * f["eligible"])


def objective(logits, adv):
    return (adv.abs() * torch.nn.functional.softplus(-2 * adv.sign() * logits)).sum()


def train(reader, kind, x, gain, prob, schedule):
    w = prior.initial(kind).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    a = targets()
    losses = []
    for idx in schedule:
        opt.zero_grad(set_to_none=True)
        rows = x[idx]
        s = prior.read(reader, rows, kind, w)
        loss = objective(prior.logits(rows, s), a[idx])
        loss.backward()
        assert torch.isfinite(w.grad).all()
        opt.step()
        losses.append(loss.item())
    return w.detach(), losses


def prepare(path):
    assert data.sha(prior.PATH) == REFERENCE
    with (
        patch.object(base, "PROMPT", policy.PROMPT),
        patch.object(base, "WORDS", policy.WORDS),
        patch.object(base, "IDS", policy.IDS),
        patch.object(prior, "train", train),
    ):
        doc, times = prior.prepare(path)
    with np.load(prior.PATH, allow_pickle=False) as f:
        for k in (
            "source",
            "names",
            "schedule",
            "off",
            "ids",
            "prompt",
            "ordinary",
            "checkNames",
        ):
            np.testing.assert_array_equal(doc[k], f[k])
    doc.update(advantage=np.array(LOCK), reference=np.array(REFERENCE))
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    data.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["checks"])
