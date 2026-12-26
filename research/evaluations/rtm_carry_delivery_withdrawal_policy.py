"""R1997. Fit paired experience/relation writes to signed withdrawal benefit."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_stopping_policy as policy
import rtm_carry_delivery_withdrawal_data as data
import torch

study = policy.study
base = policy.base
prompt = policy.policy
PATH = data.PATH.with_name("rtm-autoresearch-1997-withdrawal-policy.npz")
TIMES = PATH.with_name("rtm-autoresearch-1997-times.json")
KINDS = policy.KINDS
LOCK = "9ac719a17f2352ca4ed1c696aca954b9cf902fcae14a7adac3beaeb3f7a53c7e"


def target(prob, y):
    a = prob[..., 1:]
    b = prob[..., :1]
    delta = a - b
    label = delta.sign() * (y[..., None] - (a + b) / 2)
    return label, delta.abs()


def choose(prob, scores):
    delta = (prob[..., 1:] - prob[..., :1]).abs()
    gain = 2 * delta * scores
    best, loc = gain.max(-1)
    return torch.where(best > 1e-10, loc + 1, 0)


def fit(reader, k, x, p, y, weight, schedule):
    w = policy.initial(k).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    label, d = target(p, y[:, None, :])
    for i in schedule:
        opt.zero_grad(set_to_none=True)
        active = d[i] > 0
        if not active.any():
            losses.append(0.0)
            continue
        z = policy.read(reader, x[i][active], k, w)
        loss = (
            ((z - label[i][active]) ** 2) * (d[i] * weight[:, None, None])[active]
        ).sum() / 64
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    return w.detach(), losses


@torch.no_grad()
def audit(reader, x, w):
    z = study.write(x, w)
    both = study.net.corners(z)
    raw = reader.full(both)
    ref = study.net.joint(raw)[:, 0] / reader.scale[False]
    s = policy.read(reader, x, "internal", w)
    checks = {
        "full": float((reader.logits(both) - raw).abs().max()),
        "joint": float((ref - s).abs().max()),
    }
    for k, mask in (("experience", [0, 1]), ("relation", [1, 0]), ("both", [0, 0])):
        off = reader.score(z * z.new_tensor(mask), "internal")[:, 0]
        checks[k] = float(off.abs().max())
        assert (2 * off.abs() * x[:, 1, 1].abs() <= 1e-10).all()
    checks["restore"] = float((s - policy.read(reader, x, "internal", w)).abs().max())
    assert max(checks.values()) < 1e-8
    return checks


def prepare(path):
    assert data.sha(data.PATH) == LOCK
    with np.load(data.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == data.LOCK and str(f["train"]) == data.data.data.TRAIN
        x, p, y, weight, test, q = (
            torch.from_numpy(f[k])
            for k in ("x", "prob", "y", "weight", "test_x", "test_prob")
        )
    assert x.shape == (128, 9, 64, 2, 2, 8) and test.shape == (384, 9, 64, 2, 2, 8)
    schedule = torch.randperm(128, generator=torch.Generator().manual_seed(199701))
    active = q[..., 1:] != q[..., :1]
    rows = test[active]
    print("active", len(rows), flush=True)
    start = perf_counter()
    reader = study.net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - start}
    doc = {
        "source": np.array(LOCK),
        "names": np.array(KINDS),
        "schedule": schedule.numpy(),
        "prompt": np.array(prompt.PROMPT),
        "ids": np.array(prompt.IDS),
    }
    scores, choice, losses = [], [], []
    for k in KINDS:
        start = perf_counter()
        w, loss = fit(reader, k, x, p, y, weight, schedule)
        elapsed = perf_counter() - start
        print(k, "train", elapsed, flush=True)
        start = perf_counter()
        with torch.no_grad():
            s = torch.zeros_like(q[..., 1:])
            s[active] = torch.cat(
                [policy.read(reader, a, k, w) for a in rows.split(256)]
            )
            assert s.isfinite().all()
            act = choose(q, s)
        times[k] = [elapsed, perf_counter() - start]
        print(k, "read", times[k][1], "changed", int((act != 0).sum()), flush=True)
        if k == "internal":
            checks = audit(reader, rows[:: max(len(rows) // 16, 1)][:16], w)
        doc[k + "_weights"] = w.numpy()
        scores.append(s.numpy())
        choice.append(act.numpy().astype(np.uint8))
        losses.append(loss)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    assert all(a.grad is None for a in reader.base.net.model.parameters())
    doc.update(
        scores=np.stack(scores),
        choice=np.stack(choice),
        loss=np.stack(losses),
        ordinary=np.array([len(after), 0]),
        checkNames=np.array(list(checks)),
        checks=np.array(list(checks.values())),
    )
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(base, "PROMPT", prompt.PROMPT),
        patch.object(base, "WORDS", prompt.WORDS),
        patch.object(base, "IDS", prompt.IDS),
    ):
        doc, times = prepare(Path(sys.argv[1]))
    data.data.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["checks"])
