"""R1814. Learn shared evidence strength while preserving the masked marginal."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_receipt_frozen as frozen
import torch

trial, head, data = frozen.trial, frozen.head, frozen.data
PATH = data.root / "rtm-autoresearch-1814-preserve.npz"
TIMES = data.root / "rtm-autoresearch-1814-times.json"
KEYS = ("old", "new", "fresh")
SOURCE = "73a296a20a9b7314978348ed6153105ddbf988d79c56125f223d9764ba66dcd8"


def magnitude(received, masked, q):
    assert 0 < q.min() <= q.max() < 1
    # Round before taking square roots to avoid amplifying cancellation noise.
    return (np.abs(received - masked) / (1 - q[..., None])).round(10)


def encode(z, q):
    peers = np.stack([magnitude(v, z[2], r) for v, r in zip(z[:2], q, strict=True)])
    np.testing.assert_array_equal(peers[0], peers[1])
    np.testing.assert_allclose(peers[0], np.abs(z[0] - z[1]), atol=5.1e-11, rtol=0)
    # Only the received joint, the masked joint and its likelihood enter each row.
    norm = np.linalg.norm(peers, axis=-1, keepdims=True)
    x = np.concatenate(
        [
            np.sqrt(peers),
            np.log(np.maximum(norm, 1e-12)) / 8,
            np.ones_like(norm),
            np.broadcast_to(z[2], peers.shape),
        ],
        -1,
    )
    return torch.from_numpy(x.reshape(-1, 18))


def context(z, q):
    a, m, _ = trial.context(z, q)
    e = trial.RATES
    r = torch.from_numpy(q).ravel()

    def retention(v):
        return (1 - 2 * e) * v / (e + (1 - 2 * e) * v)

    d = retention(r)
    cap = retention(torch.maximum(r, 1 - r)).reciprocal()
    return a[None].expand_as(d), m[None].expand_as(d), d, cap


def predict(ctx, s):
    a, m, d, cap = ctx
    h = torch.minimum(2 * s.sigmoid(), cap)
    return m + (h * d) * (a - m)


def fit(model, x, ctx, target, steps, k):
    y, original = target
    mass = 2 * torch.where(original, 1 - trial.RATES, trial.RATES)
    w = (
        x.new_zeros(1 if k == "constant" else 2)
        if k in ("constant", "norm")
        else head.initial()
    ).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    for i, batch in enumerate(steps):
        opt.zero_grad(set_to_none=True)
        s = trial.correction(model, x[batch], w, k)
        if i == 0:
            assert s.abs().max() < 1e-10
        pred = predict(tuple(v[:, batch] for v in ctx), s)
        loss = (mass[:, batch] * (pred - y[batch]).square()).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        if i == 0:
            first = float(w.grad.norm())
            assert first > 0
        opt.step()
        trace.append(loss.item())
    return w.detach(), np.array(trace), first


def verify(z, q, p):
    e = trial.RATES.numpy().reshape(3, 1, 1, 1, 1)
    c = e + (1 - 2 * e) * q[None, None]
    raw = z[..., 1::2].sum(-1)
    a, m = raw[:2], raw[2]
    assert (p >= np.minimum(a, m) - 1e-10).all() and (
        p <= np.maximum(a, m) + 1e-10
    ).all()
    err = float(np.abs((p * c).sum(2) - m).max())
    assert err < 1e-10
    for k in ("off", "no_episode", "no_relation"):
        np.testing.assert_allclose(
            p[:, trial.NAMES.index(k)],
            trial.predict(trial.context(z, q), 0.0).numpy().reshape(3, 2, 256, 7),
            atol=1e-10,
            rtol=0,
        )
    return err


def inputs():
    assert (
        data.seal.sha(data.PATH) == head.LOCK
        and data.seal.sha(frozen.panel.PATH) == SOURCE
    )
    with np.load(data.PATH, allow_pickle=False) as f:
        target = trial.training(f)
        rows = {key: (f[key], f[key + "Weight"]) for key in ("train", "old", "new")}
    with np.load(frozen.panel.PATH, allow_pickle=False) as f:
        rows["fresh"] = data.extract(f["latest"], f["joint"], f["weight"])[1:]
    return rows, target


@torch.no_grad()
def read(model, x, ctx, w, k):
    s = torch.cat([trial.correction(model, b, w, k) for b in x.split(128)])
    before, after = s.chunk(2)
    torch.testing.assert_close(before, after, rtol=0, atol=1e-10)
    p = predict(ctx, s)
    return p.numpy().reshape(3, 2, 256, 7), s.numpy().reshape(2, 256, 7)


def prepare(path):
    rows, target = inputs()
    start = perf_counter()
    model = head.Reader(path)
    times = {"model": perf_counter() - start, "fit": {}, "read": {}}
    before = model.base.net.ordinary()
    steps = head.order()
    doc = {
        "names": np.array(trial.NAMES),
        "order": steps.numpy(),
        "sources": np.array([head.LOCK, SOURCE]),
    }
    weights = {}
    x = encode(*rows["train"])
    ctx = context(*rows["train"])
    for k in trial.KINDS:
        start = perf_counter()
        w, trace, grad = fit(model, x, ctx, target, steps, k)
        times["fit"][k] = perf_counter() - start
        weights[k] = w
        doc[k + "W"] = w.numpy()
        doc[k + "Trace"] = trace
        doc[k + "Grad"] = np.array(grad)
        print(k, times["fit"][k], flush=True)
    samples = []
    for key in KEYS:
        x = encode(*rows[key])
        ctx = context(*rows[key])
        samples.append(x)
        forecasts = []
        scores = []
        for k in trial.NAMES:
            start = perf_counter()
            p, s = read(model, x, ctx, weights.get(k, weights["internal"]), k)
            times["read"][k] = times["read"].get(k, 0.0) + perf_counter() - start
            forecasts.append(p)
            scores.append(s)
        doc[key] = np.stack(forecasts, 1)
        doc[key + "Offset"] = np.stack(scores)
        doc[key + "Error"] = np.array(verify(*rows[key], doc[key]))
        replay, _ = read(model, x, ctx, weights["internal"], "internal")
        np.testing.assert_array_equal(replay, forecasts[0])
        print(key, doc[key + "Error"], flush=True)
    doc["checks"] = np.array(head.check(model, torch.cat(samples), weights["internal"]))
    assert before.shape == (6, 248320) and torch.equal(
        before, model.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 248320, 0])
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    head.io.save(doc, times, PATH, TIMES, 1814)
