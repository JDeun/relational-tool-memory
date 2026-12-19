"""R2014. Learn bounded posterior updates with a matched four-corner ablation."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability as source
import torch

train = source.train
prior = train.prior
policy = prior.policy
base = prior.base
prompt = prior.prompt
KINDS = (*train.KINDS, "relationOff")
PATH = source.PATH.with_name("rtm-autoresearch-2014-reliability-policy.npz")
TIMES = PATH.with_name("rtm-autoresearch-2014-times.json")
LOCK = "ef31c02c39e4a99276ef1a7f93d0f385f595ea233b010d76177ea187fde9979f"


def apply_score(state, score, keep):
    # Algebraic equivalent of logit(z) + tanh(score), with an exact zero offset.
    z, a, b = state.unbind(-1)
    shift = torch.expm1(score.tanh())
    change = z * (1 - z) * shift / (1 + z * shift)
    return keep + change * (b - a)


def read(reader, x, k, w):
    if k == "relationOff":
        writes = prior.study.write(x, w)
        return reader.score(writes * writes.new_tensor([1.0, 0.0]), "internal")[:, 0]
    return policy.read(reader, x, k, w)


def inputs():
    assert source.sha(source.PATH) == LOCK
    assert (
        source.sha(train.source.PATH) == train.LOCK
        and source.sha(prior.PATH) == train.BASELINE
    )
    with (
        np.load(source.PATH, allow_pickle=False) as f,
        np.load(train.source.PATH, allow_pickle=False) as d,
        np.load(prior.PATH, allow_pickle=False) as prev,
    ):
        assert (
            str(f["source"]) == train.LOCK
            and str(f["posterior"]) == source.endpoint.LOCK
        )
        batch = []
        for prefix in ("", "test_"):
            x, states, keep, slot = (
                torch.from_numpy(f[prefix + k]) for k in ("x", "state", "keep", "slot")
            )
            np.testing.assert_array_equal(keep.numpy(), d[prefix + "prob"][..., 0])
            z, a, b = states.unbind(-1)
            assert torch.all((z > 0) & (z < 1))
            torch.testing.assert_close(keep, a + z * (b - a), rtol=0, atol=2e-12)
            assert (x[slot == 0] == 0).all()
            batch.append((x, states, keep, slot != 0))
        return (
            *batch,
            torch.from_numpy(d["y"]),
            torch.from_numpy(d["weight"]),
            torch.from_numpy(prev["schedule"]),
        )


def fit(reader, k, batch, y, weight, order):
    x, state, keep, valid = batch
    w = policy.initial(k).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for i in order:
        opt.zero_grad(set_to_none=True)
        mask = valid[i]
        if not mask.any():
            losses.append(0.0)
            continue
        s = read(reader, x[i][mask], k, w)
        p = apply_score(state[i][mask], s, keep[i][mask])
        target = y[i].expand_as(mask)[mask]
        diff = (p - target) ** 2 - (keep[i][mask] - target) ** 2
        loss = (diff * weight[:, None].expand_as(mask)[mask]).sum() / 64
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    return w.detach(), losses


def prepare(path):
    batch, held, y, weight, order = inputs()
    test, state, keep, valid = held
    rows = test[valid]
    assert rows.shape == (69211, 2, 8) and int(batch[-1].sum()) == 25462
    t = perf_counter()
    reader = prior.study.net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - t}
    doc = {
        "source": np.array(LOCK),
        "schedule": order.numpy(),
        "names": np.array(KINDS),
        "prompt": np.array(prompt.PROMPT),
        "ids": np.array(prompt.IDS),
    }
    scores, forecasts, losses = [], [], []
    for k in KINDS:
        t = perf_counter()
        if k == "relationOff":
            params = torch.from_numpy(doc["internal_weights"])
        else:
            params, loss = fit(reader, k, batch, y, weight, order)
            doc[k + "_weights"] = params.numpy()
            losses.append(loss)
        elapsed = perf_counter() - t
        print(k, "train", elapsed, flush=True)
        t = perf_counter()
        with torch.no_grad():
            score = torch.zeros_like(keep)
            score[valid] = torch.cat(
                [read(reader, row, k, params) for row in rows.split(256)]
            )
            pred = apply_score(state, score, keep)
            assert (
                torch.isfinite(score).all()
                and -1e-12 <= pred.min() <= pred.max() <= 1 + 1e-12
            )
            assert torch.equal(pred[~valid], keep[~valid])
        times[k] = [elapsed, perf_counter() - t]
        print(
            k,
            "read",
            times[k][1],
            "delta",
            float((pred - keep).abs().max()),
            flush=True,
        )
        if k == "internal":
            audit = prior.audit(reader, rows[:: len(rows) // 16][:16], params)
        if k == "relationOff":
            assert torch.equal(pred, keep) and not score.any()
        scores.append(score.numpy())
        forecasts.append(pred.numpy())
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    assert all(a.grad is None for a in reader.base.net.model.parameters())
    doc.update(
        scores=np.stack(scores),
        forecast=np.stack(forecasts),
        loss=np.stack(losses),
        ordinary=np.array([len(after), 0]),
        checkNames=np.array(list(audit)),
        checks=np.array(list(audit.values())),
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
    source.data.data.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["checks"])
