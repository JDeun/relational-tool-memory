"""R2333–2335. Weight all four interaction outputs by the current cause distribution."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_alarm_sharp as base
import torch

test, model, data = base.test, base.model, base.data
study = test.old.study
FIT = ("internal", "mixed", "direct", "rotate")
READ = (*FIT, "relationOff", "postRotate", "linearized")
WORDS = (" stable", " changed", " faulty", " restored")
PATH = base.PATH.with_name("rtm-autoresearch-2335-causes.npz")
TIME = PATH.with_suffix(".json")


def masses(x):
    # Timeline.record -> utility.features. Waiting means no change so far.
    return torch.stack([x[..., 0, 6], x[..., 1, 2], x[..., 1, 3], x[..., 1, 1]], -1)


def combine(p, v):
    assert p.shape == v.shape and p.shape[-1] == 4
    return (p * v).sum(-1)


def validate(x):
    p = masses(x)
    assert torch.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 + 1e-12
    err = float(abs(p.sum(-1) - 1).max())
    assert err < 1e-12
    return err


def tokens(reader, rows, w, kind):
    z = model.write(rows, w)
    if kind == "relationOff":
        z = z * z.new_tensor([1.0, 0.0])
        kind = "internal"
    if kind == "postRotate":
        kind = "rotate"
    if kind == "linearized":
        kind = "mixed"
    return reader.score(z, kind)


def train(reader, x, r, cut, kind, pool=None):
    w = model.policy.policy.initial(kind).requires_grad_()
    assert w.numel() == 128 and torch.equal(w, model.policy.policy.initial("internal"))
    opt = torch.optim.Adam([w], lr=0.01)
    weights = torch.from_numpy(test.W)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        rows = x[i].reshape(-1, 2, 8)
        p = masses(rows) if pool is None else pool[i].reshape(-1, 4)
        scores = combine(p, tokens(reader, rows, w, kind)).reshape(9, 3)
        logits = base.fit.logits(x[i], scores, cut, True)
        loss = -(weights @ base.expected(logits, r[i], 2))
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    return w.detach(), np.array(losses)


def audit(reader, rows, w):
    z = model.write(rows, w)
    corners = model.net.corners(z)
    full = reader.full(corners)
    v = reader.score(z, "internal")
    checks = [
        (full - reader.logits(corners)).abs().max(),
        (model.net.joint(full) / reader.scale[False] - v).abs().max(),
    ]
    for mask in ([0, 1], [1, 0], [0, 0]):
        checks.append(reader.score(z * z.new_tensor(mask), "internal").abs().max())
    checks.append((reader.score(model.write(rows, w), "internal") - v).abs().max())
    checks = torch.stack(checks)
    assert checks.max() < 1e-8
    return checks.numpy()


def run(path, *, pooling=None, output=PATH, signed=False):
    assert not signed or pooling is not None
    assert (
        model.sha(study.INPUT) == study.SOURCE
        and model.sha(study.WEIGHTS) == study.LOCK
    )
    assert model.net.base.WORDS == WORDS
    x, held, reward, cut = data.anchor.load(data.SOURCE)
    x, reward = x[..., :3, :, :].contiguous(), reward[..., :4].contiguous()
    with np.load(study.INPUT) as f:
        np.testing.assert_array_equal(held[..., :3, :, :].numpy(), f["x"])
        rows = torch.from_numpy(f["x"].reshape(-1, 2, 8))
    errs = [validate(x), validate(rows)]
    train_pool = None
    read_pool = masses(rows)
    if pooling is not None:
        train_pool, read_pool, key = pooling
        for p, shape in [(train_pool, (128, 9, 3, 4)), (read_pool, (384, 9, 3, 4))]:
            assert p.shape == shape and p.isfinite().all()
            assert p.abs().sum(-1).max() <= 1 + 1e-12
            if signed:
                assert p.sum(-1).abs().max() < 1e-12
            else:
                assert p.min() >= 0
        read_pool = read_pool.reshape(-1, 4)
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    h, scale = reader.h[False], reader.scale[False]
    with np.load(study.WEIGHTS) as f:
        np.testing.assert_array_equal(f["schedule"], model.order().numpy())
        assert cut == float(f["cut"]) and scale == float(f["scale"])
    out = {
        "source": np.array(data.SOURCE),
        "input": np.array(study.SOURCE),
        "order": model.order().numpy(),
        "names": np.array(READ),
        "words": np.array(WORDS),
        "massErrors": np.array(errs),
        "cut": np.array(cut),
        "scale": np.array(scale),
        "h": h.numpy(),
    }
    if pooling is not None:
        out["pooling"] = np.array(key)
    times = {"setup": perf_counter() - start, "train": {}, "read": {}}
    for k in FIT:
        start = perf_counter()
        w, loss = train(reader, x, reward, cut, k, train_pool)
        times["train"][k] = perf_counter() - start
        out[k], out[k + "_loss"] = w.numpy(), loss
        print(k, times["train"][k], flush=True)
    values = []
    with torch.no_grad():
        out["checks"] = np.stack(
            [
                audit(reader, rows[::648], torch.from_numpy(out[k]))
                for k in ("internal", "rotate")
            ]
        )
        for k in READ:
            w = torch.from_numpy(out[k if k in FIT else "internal"])
            start = perf_counter()
            v = torch.cat([tokens(reader, b, w, k) for b in rows.split(256)])
            times["read"][k] = perf_counter() - start
            assert v.isfinite().all() and abs(v.mean(-1)).max() < 1e-10
            if k == "relationOff":
                assert v.abs().max() < 1e-10
                v.zero_()
            if k in ("mixed", "linearized"):
                b = w[0] @ h @ w[1].T / scale
                calc = torch.einsum("ni,kij,nj->nk", rows[:, 0], b, rows[:, 1])
                torch.testing.assert_close(v, calc, atol=1e-10, rtol=0)
                out[k + "_matrix"] = b.numpy()
            values.append(v)
        assert before.shape == (6, 248320) and torch.equal(
            before, reader.base.net.ordinary()
        )
        out["ordinary"] = np.array([6, 0])
        out["tokens"] = torch.stack(values).reshape(len(READ), 384, 9, 3, 4).numpy()
        out["scores"] = (
            torch.stack([combine(read_pool, v) for v in values])
            .reshape(len(READ), 384, 9, 3)
            .numpy()
        )
    model.save(output, out)
    timing = output.with_suffix(".json")
    if not timing.exists():
        with timing.open("x") as f:
            print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
