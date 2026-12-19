"""R1799. Learn a correction to common filter odds from expected tool risk."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_receipt_tool as tool
import torch

head, data = tool.trial, tool.data
KINDS = (*head.KINDS, "constant")
NAMES = (*head.NAMES, "constant")
PATH = data.root / "rtm-autoresearch-1799-objective.npz"
TIMES = data.root / "rtm-autoresearch-1799-times.json"
RATES = torch.tensor(tool.RATES, dtype=torch.float64)[:, None]


def training(f):
    past, y, _ = head.base.training()
    steps = torch.from_numpy(f["trainSteps"])
    assert steps.shape == (128, 7)
    ref = (2 * past[:, 8:]).reshape(128, 64, 8)[torch.arange(128)[:, None], steps]
    torch.testing.assert_close(ref, torch.from_numpy(f["train"][0]), atol=1e-10, rtol=0)
    labels = y.reshape(128, 64).gather(1, steps).ravel()
    assert torch.all((labels == 0) | (labels == 1))
    return labels.repeat(2), torch.arange(2 * labels.numel()) < labels.numel()


def context(z, q):
    a, m = (
        torch.from_numpy(z[:2, ..., 1::2].sum(-1)).ravel(),
        torch.from_numpy(z[2, ..., 1::2].sum(-1)).ravel().repeat(2),
    )
    r = torch.from_numpy(q).ravel()
    assert 0 < r.min() <= r.max() < 1
    w = RATES / (RATES + (1.0 - 2 * RATES) * r)
    return a, m, w.logit()


def correction(model, x, w, k):
    if k == "constant":
        return w.expand(len(x))
    if k == "off":
        return torch.zeros_like(x[:, 0])
    if k == "norm":
        return x[:, 8:10] @ w
    z = head.writes(x, w, k)
    if k in ("direct", "nonlinear"):
        t = z.tanh() if k == "nonlinear" else z
        return (t[..., 0] * t[..., 1]).sum(-1)
    if k in ("mixed", "same_mixed"):
        return ((z[..., 0] @ model.h[False]) * z[..., 1]).sum(-1) / model.scale[False]
    assert k in ("internal", "permuted", "no_episode", "no_relation")
    swap = k == "permuted"
    return (
        head.difference(head.core.joint(model.logits(head.core.corners(z), swap)))
        / model.scale[swap]
    )


def predict(ctx, s):
    a, m, prior = ctx
    return a + (prior + s).sigmoid() * (m - a)


def fit(model, x, ctx, target, steps, k):
    y, original = target
    mass = 2 * torch.where(original, 1 - RATES, RATES)
    a, m, prior = ctx
    w = (
        x.new_zeros(1 if k == "constant" else 2)
        if k in ("constant", "norm")
        else head.initial()
    ).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    for i, batch in enumerate(steps):
        opt.zero_grad(set_to_none=True)
        s = correction(model, x[batch], w, k)
        if i == 0:
            assert s.abs().max() < 1e-10
        p = predict((a[batch], m[batch], prior[:, batch]), s)
        loss = (mass[:, batch] * (p - y[batch]).square()).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        if i == 0:
            first = float(w.grad.norm())
            assert first > 0
        opt.step()
        trace.append(loss.item())
    return w.detach(), np.array(trace), first


@torch.no_grad()
def read(model, x, ctx, w, k):
    s = torch.cat([correction(model, b, w, k) for b in x.split(128)])
    if k != "constant":
        torch.testing.assert_close(
            s[:32].sigmoid(), head.predict(model, x[:32], w, k), atol=1e-10, rtol=0
        )
    p = predict(ctx, s)
    assert p.isfinite().all() and 0 <= p.min() <= p.max() <= 1
    return p.reshape(3, 2, 256, 7).numpy(), s.reshape(2, 256, 7).numpy()


def prepare(path):
    assert data.seal.sha(data.PATH) == head.LOCK
    with np.load(data.PATH, allow_pickle=False) as f:
        target = training(f)
        rows = {
            k: (head.encode(f[k]), context(f[k], f[k + "Weight"]))
            for k in ("train", *tool.KEYS)
        }
    start = perf_counter()
    model = head.Reader(path)
    elapsed = {"model": perf_counter() - start, "fit": {}, "read": {}}
    before = model.base.net.ordinary()
    steps = head.order()
    doc = {
        "inputs": np.array(head.LOCK),
        "names": np.array(NAMES),
        "rates": RATES.ravel().numpy(),
        "order": steps.numpy(),
        "training": np.array(head.base.seal.fixed.direct.SOURCE),
    }
    weights = {}
    for k in KINDS:
        start = perf_counter()
        w, trace, first = fit(model, *rows["train"], target, steps, k)
        elapsed["fit"][k] = perf_counter() - start
        weights[k] = w
        doc[k + "W"] = w.numpy()
        doc[k + "Trace"] = trace
        doc[k + "Grad"] = np.array(first)
        print(k, elapsed["fit"][k], flush=True)
    for key in tool.KEYS:
        forecasts = []
        offsets = []
        for k in NAMES:
            start = perf_counter()
            p, s = read(model, *rows[key], weights.get(k, weights["internal"]), k)
            elapsed["read"][k] = elapsed["read"].get(k, 0.0) + perf_counter() - start
            forecasts.append(p)
            offsets.append(s)
        doc[key] = np.stack(forecasts, axis=1)
        doc[key + "Offset"] = np.stack(offsets)
        for k in ("no_episode", "no_relation"):
            np.testing.assert_allclose(
                doc[key][:, NAMES.index(k)],
                doc[key][:, NAMES.index("off")],
                atol=1e-10,
                rtol=0,
            )
        replay, _ = read(model, *rows[key], weights["internal"], "internal")
        np.testing.assert_array_equal(replay, forecasts[NAMES.index("internal")])
    x = torch.cat([rows[k][0] for k in tool.KEYS])
    doc["checks"] = np.array(head.check(model, x, weights["internal"]))
    assert before.shape == (6, 248320) and torch.equal(
        before, model.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 248320, 0])
    return doc, elapsed


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    head.io.save(doc, times, PATH, TIMES, 1799)
