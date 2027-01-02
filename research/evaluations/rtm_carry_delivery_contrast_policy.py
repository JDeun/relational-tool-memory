"""R1963. Train on within-prefix differences before deciding to verify."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_paired as paired
import torch

old = paired.center.model
policy = paired.policy
data = paired.data
INDEX = torch.from_numpy(paired.siblings())
PATH = data.PATH.with_name("rtm-autoresearch-1963-contrast.npz")
TIMES = PATH.with_name("rtm-autoresearch-1963-times.json")


def contrast(s):
    assert s.shape[-1] == len(INDEX)
    return (s - s[..., INDEX]) / 2


def train(reader, kind, x, gain, prob, schedule):
    w = policy.initial(kind).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    a = old.targets()
    losses = []
    for idx in schedule:
        opt.zero_grad(set_to_none=True)
        rows = x[idx]
        s = policy.read(reader, rows, kind, w)
        loss = old.objective(policy.logits(rows, contrast(s)), a[idx])
        loss.backward()
        assert torch.isfinite(w.grad).all()
        opt.step()
        losses.append(loss.item())
    return w.detach(), losses


def choose(x, s):
    diff = contrast(s)
    selected = policy.choose(x, diff).numpy()
    np.testing.assert_array_equal(selected, paired.choose(x, 2 * diff.tanh().numpy()))
    return selected


def prepare(path):
    assert data.sha(old.PATH) == paired.center.REF
    with patch.object(old, "train", train):
        doc, times = old.prepare(path)
    with np.load(old.PATH, allow_pickle=False) as f:
        for k in (
            "source",
            "advantage",
            "reference",
            "schedule",
            "off",
            "names",
            "prompt",
            "ids",
            "checkNames",
            "ordinary",
        ):
            np.testing.assert_array_equal(doc[k], f[k])
    x = policy.batch()[-1]
    s = torch.from_numpy(doc["scores"])
    np.testing.assert_array_equal(choose(x, torch.zeros_like(s[0])), doc["off"])
    start = perf_counter()
    ranks = choose(x[None], s)
    times["contrastAndCheck"] = perf_counter() - start
    doc.update(
        choice=ranks.astype(np.uint8),
        prior=np.array(paired.center.REF),
        siblings=INDEX.numpy(),
    )
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    data.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["checks"])
