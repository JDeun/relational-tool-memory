"""R1934. Learn when to spend the single lookup with the two-write Qwen reader."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_stopping_data as data
import torch

policy = data.policy
study = policy.study
base = policy.base
KINDS = study.KINDS + ("mlp",)
INDEX = torch.from_numpy(data.INDEX)
PATH = data.PATH.with_name("rtm-autoresearch-1934-stopping-policy.npz")
TIMES = PATH.with_name("rtm-autoresearch-1934-times.json")
LOCK = "a258edecfd4754d6a24bfa74b3f95bfd3d7a2737f9b6ad3bc9531e539b4a80d1"


def initial(kind):
    if kind == "mlp":
        w = torch.zeros(127, dtype=torch.float64)
        w[:112] = (
            torch.randn(
                (112,), generator=torch.Generator().manual_seed(167301), dtype=w.dtype
            )
            * 0.1
        )
        return w
    return study.net.initial()


def read(reader, x, kind, w):
    if kind == "mlp":
        hidden = x.flatten(1) @ w[:112].reshape(16, 7) + w[112:119]
        return hidden.tanh() @ w[119:126] + w[126]
    return reader.score(study.write(x, w), kind)[:, 0]


def logits(x, s):
    return torch.log((x[..., 1, 5] + 0.00001) / 0.01001) + 2 * s.tanh()


def choose(x, s):
    hits = logits(x, s) >= 0
    hits = torch.where(s == 0, x[..., 1, 5] >= 0.01, hits)
    flags = hits[..., INDEX]
    end = torch.ones_like(flags[..., :1, :])
    return torch.cat((flags, end), dim=-2).long().argmax(-2)


def probabilities(logit):
    stop = (2 * logit[INDEX]).sigmoid()
    one = torch.ones_like(stop[:1])
    alive = torch.cat((one, 1 - stop)).cumprod(0)
    return alive * torch.cat((stop, one))


def train(reader, kind, x, gain, prob, schedule):
    w = initial(kind).requires_grad_()
    optimizer = torch.optim.Adam([w], lr=0.01)
    losses = []
    for idx in schedule:
        optimizer.zero_grad(set_to_none=True)
        rows = x[idx]
        s = read(reader, rows, kind, w)
        pi = probabilities(logits(rows, s))
        torch.testing.assert_close(
            pi.sum(0), torch.ones_like(prob[idx]), rtol=0, atol=1e-12
        )
        loss = -(pi * gain[idx] * prob[idx]).sum()
        loss.backward()
        assert torch.isfinite(w.grad).all()
        optimizer.step()
        losses.append(loss.item())
    return w.detach(), losses


@torch.no_grad()
def audit(reader, x, w):
    z = study.write(x, w)
    corners = study.net.corners(z)
    raw = reader.full(corners)
    ref = study.net.joint(raw)[:, 0] / reader.scale[False]
    s = reader.score(z, "internal")[:, 0]
    checks = {
        "full": float((raw - reader.logits(corners)).abs().max()),
        "joint": float((ref - s).abs().max()),
    }
    assert torch.equal(logits(x, s) >= 0, logits(x, ref) >= 0)
    for k, mask in (("experience", [0, 1]), ("relation", [1, 0]), ("both", [0, 0])):
        off = reader.score(z * z.new_tensor(mask), "internal")[:, 0]
        checks[k] = float(off.abs().max())
        assert torch.equal(logits(x, off) >= 0, x[:, 1, 5] >= 0.01)
    checks["restore"] = float((read(reader, x, "internal", w) - s).abs().max())
    assert max(checks.values()) < 1e-8
    return checks


def batch():
    assert data.sha(data.PATH) == LOCK and data.sha(data.study.PATH) == data.bound.LOCK
    with np.load(data.PATH, allow_pickle=False) as f:
        assert (
            str(f["source"]) == data.bound.LOCK and str(f["train"]) == data.data.TRAIN
        )
        return tuple(torch.from_numpy(f[k]) for k in ("x", "gain", "prob", "test"))


def prepare(path):
    x, gain, prob, test = batch()
    assert x.shape == (128, 254, 2, 8) and test.shape == (384, 254, 2, 8)
    assert prob.shape == (128, 256) and gain.shape == (128, 8, 256)
    with np.load(data.study.PATH, allow_pickle=False) as old:
        off = choose(test, torch.zeros_like(test[..., 1, 5])).numpy()
        np.testing.assert_array_equal(off, old["decisions"][:, 0, 0])
    schedule = torch.randperm(128, generator=torch.Generator().manual_seed(193401))
    start = perf_counter()
    reader = study.net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - start, "train": {}, "read": {}}
    doc = {
        "source": np.array(LOCK),
        "names": np.array(KINDS),
        "schedule": schedule.numpy(),
        "off": off,
        "prompt": np.array(policy.PROMPT),
        "ids": np.array(policy.IDS),
    }
    a = test.reshape(-1, 2, 8)
    scores, choices, losses = [], [], []
    for k in KINDS:
        start = perf_counter()
        w, loss = train(reader, k, x, gain, prob, schedule)
        times["train"][k] = perf_counter() - start
        print(k, "train", times["train"][k], flush=True)
        start = perf_counter()
        with torch.no_grad():
            s = torch.cat([read(reader, u, k, w) for u in a.split(256)]).reshape(
                len(test), 254
            )
            sel = choose(test, s)
        times["read"][k] = perf_counter() - start
        doc[k + "_weights"] = w.numpy()
        losses.append(loss)
        scores.append(s.numpy())
        choices.append(sel.numpy().astype(np.uint8))
        if k == "internal":
            checks = audit(reader, a[::6096], w)
        print(k, "read", times["read"][k], flush=True)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    assert all(q.grad is None for q in reader.base.net.model.parameters())
    doc.update(
        choice=np.stack(choices),
        scores=np.stack(scores),
        loss=np.stack(losses),
        ordinary=np.array([len(after), 0]),
        checkNames=np.array(list(checks)),
        checks=np.array(list(checks.values())),
    )
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(base, "PROMPT", policy.PROMPT),
        patch.object(base, "WORDS", policy.WORDS),
        patch.object(base, "IDS", policy.IDS),
    ):
        doc, times = prepare(Path(sys.argv[1]))
    data.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["checks"])
