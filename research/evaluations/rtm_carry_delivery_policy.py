"""R1912. Rank four confirmations for one signed check using two internal writes."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_review_data as data
import rtm_carry_probe_temporal as study
import torch

LOCK = "c08a3152111336e64fcbbcecd4027aa6147250c4fbd26c347253d976afa92e7c"
PATH = data.PATH.with_name("rtm-autoresearch-1912-policy.npz")
TIMES = PATH.with_name("rtm-autoresearch-1912-times.json")
PROMPT = "Given a past experience and a current relation, decide how to handle this report for future tool requests. Choose verify, keep, ignore or wait. Action:"
WORDS = (" verify", " keep", " ignore", " wait")
IDS = [9845, 2426, 9738, 3655]
base = study.net.base


def inputs():
    assert study.sha(data.PATH) == LOCK
    with np.load(data.PATH, allow_pickle=False) as f:
        assert str(f["held"]) == data.HELD and str(f["source"]) == data.TRAIN
        return tuple(torch.from_numpy(f[k]) for k in ("x", "cost", "prob", "test"))


def score(x, s):
    return 0.5 * torch.log(x[..., 1, 6] + 1e-5) + 4 * s.tanh()


def choose(x, s):
    value = score(x, s)
    # For a withdrawn joint response preserve the tie rule on raw impact.
    value = torch.where((s.abs().amax(-1, keepdim=True) < 1e-10), x[..., 1, 6], value)
    return (value >= value.amax(-1, keepdim=True) - 1e-12).long().argmax(-1)


def train(reader, kind, x, cost, prob, schedule):
    w = study.net.initial().requires_grad_()
    optimizer = torch.optim.Adam([w], lr=0.01)
    losses = []
    for idx in schedule:
        optimizer.zero_grad(set_to_none=True)
        rows = x[idx]
        z = study.write(rows.reshape(-1, 2, 8), w)
        s = reader.score(z, kind)[:, 0].reshape(-1, 4)
        pi = score(rows, s).softmax(-1)
        risk = cost[idx]
        loss = (
            (pi * (risk - risk.mean(-1, keepdim=True))).sum(-1) * 16 * prob[idx]
        ).mean()
        loss.backward()
        assert torch.isfinite(w.grad).all()
        optimizer.step()
        losses.append(loss.item())
    return w.detach(), losses


@torch.no_grad()
def audit(reader, x, w):
    a = x.reshape(-1, 2, 8)
    z = study.write(a, w)
    raw = reader.full(study.net.corners(z))
    ref = study.net.joint(raw)[:, 0] / reader.scale[False]
    s = reader.score(z, "internal")[:, 0]
    checks = {
        "full": float((raw - reader.logits(study.net.corners(z))).abs().max()),
        "joint": float((ref - s).abs().max()),
    }
    assert torch.equal(choose(x, s.view(-1, 4)), choose(x, ref.view(-1, 4)))
    for name, mask in (("experience", [0, 1]), ("relation", [1, 0]), ("both", [0, 0])):
        off = reader.score(z * z.new_tensor(mask), "internal")[:, 0].view(-1, 4)
        checks[name] = float(off.abs().max())
        assert torch.equal(choose(x, off), choose(x, torch.zeros_like(off)))
    back = reader.score(study.write(a, w), "internal")[:, 0]
    checks["restore"] = float((back - s).abs().max())
    assert max(checks.values()) < 1e-8
    return checks


def _prepare(path, batch):
    x, c, p, test = batch
    assert (
        x.shape == (128, 16, 4, 2, 8)
        and c.shape == (128, 16, 4)
        and p.shape == (128, 16)
    )
    with np.load(data.study.PATH, allow_pickle=False) as old:
        off = choose(test, torch.zeros_like(test[..., 1, 6]))
        np.testing.assert_array_equal(off.numpy(), old["choice"][0])
    start = perf_counter()
    reader = study.net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - start, "train": {}, "read": {}}
    schedule = torch.randint(
        2048, (64, 32), generator=torch.Generator().manual_seed(191201)
    )
    weights = []
    losses = []
    choices = []
    scores = []
    a = test.reshape(-1, 2, 8)
    for k in study.KINDS:
        start = perf_counter()
        w, loss = train(
            reader, k, x.reshape(-1, 4, 2, 8), c.reshape(-1, 4), p.ravel(), schedule
        )
        times["train"][k] = perf_counter() - start
        start = perf_counter()
        with torch.no_grad():
            s = torch.cat(
                [reader.score(study.write(u, w), k)[:, 0] for u in a.split(256)]
            ).reshape(384, 16, 4)
            sel = choose(test, s)
        times["read"][k] = perf_counter() - start
        weights.append(w.numpy())
        losses.append(loss)
        choices.append(sel.numpy())
        scores.append(s.numpy())
        if k == "internal":
            checks = audit(reader, test.reshape(-1, 4, 2, 8)[::1536], w)
        print(k, times["train"][k], times["read"][k], flush=True)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    assert all(q.grad is None for q in reader.base.net.model.parameters())
    return {
        "source": np.array(LOCK),
        "names": np.array(study.KINDS),
        "prompt": np.array(PROMPT),
        "ids": np.array(IDS),
        "weights": np.stack(weights),
        "loss": np.array(losses),
        "choice": np.stack(choices),
        "scores": np.stack(scores),
        "schedule": schedule.numpy(),
        "off": off.numpy(),
        "checkNames": np.array(list(checks)),
        "checks": np.array(list(checks.values())),
        "ordinary": np.array([len(after), 0]),
    }, times


def prepare(path, *, batch=None):
    with (
        patch.object(base, "PROMPT", PROMPT),
        patch.object(base, "WORDS", WORDS),
        patch.object(base, "IDS", IDS),
    ):
        return _prepare(path, inputs() if batch is None else batch)


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(study.sha(PATH), doc["checks"])
