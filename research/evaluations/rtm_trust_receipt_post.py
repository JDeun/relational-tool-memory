"""R1512–13. Learn a post-check trust coefficient from a frozen Qwen read."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_receipt_horizon as h
import rtm_trust_receipt_panel as panel
import torch

fit, b, digest = h.fit, h.b, h.digest
query = fit.query
PATH = panel.root / "rtm-autoresearch-1513-read.json.gz"
READ = {
    "rtm": query.PRIMARY,
    "permuted": "query_permuted",
    "tangent": "query_linear",
    **{k: k for k in fit.fit.KINDS},
}
ABLATE = {
    "episode": "query_episode",
    "relation": "query_relation",
    "same": "query_same_linear",
}


def encode(data):
    x, m, f = fit.features(data)
    mass = m.numpy().reshape(256, 64, 4)
    p, q, value = h.plan.split(mass, f.numpy().reshape(256, 64, 4))
    a = h.plan.choose(value)
    step, side = a.T
    ix = np.arange(256)
    yes = x.numpy().reshape(2, 256, 64, 8)[side, ix].astype(float)
    pair = q[ix, :, side, :]
    mask = ((np.arange(4)[None, :] >> side[:, None]) & 1).astype(bool)
    r = np.stack([(mass * sub[:, None, :]).sum(-1) for sub in (~mask, mask)], 2)
    assert np.all(r > 0)
    age = np.arange(64)[None, :] - step[:, None]
    live = age >= 0
    features = []
    for k in range(2):
        u, v = pair[:, :, k], pair[:, :, 1 - k]
        cols = [
            np.ones_like(u),
            2 * r[:, :, k] - 1,
            2 * u - 1,
            2 * v - 1,
            u - v,
            abs(u - v),
            (2 * k - 1) * yes[:, :, 6],
            2 * age / 63 - 1,
        ]
        features.append(np.where(live[:, :, None], np.stack(cols, -1), 0))
    vec = torch.tensor(np.stack(features).reshape(-1, 8), dtype=torch.float32)
    assert torch.isfinite(vec).all() and vec.abs().max() <= 1
    delta = np.where(live[:, :, None], pair - p[:, :, None], 0)
    return vec, a, tuple(map(torch.tensor, (p, delta, r)))


def predict(info, s):
    p, d, r = info
    weight = torch.sigmoid(torch.log(14 * r) + 4 * torch.tanh(s.double()))
    return p[..., None] + weight * d


def risk(pred, y, bit, flip=None):
    n = len(pred)
    assert pred.shape == (*y.shape, 2) and bit.shape == (n,)
    loss = (pred - y[..., None]).square().mean(1)
    rows = torch.arange(n)
    good = loss[rows, bit]
    bad = loss[rows, 1 - bit]
    if flip is None:
        extra = torch.cat([good.new_zeros(1), bad - good])
        flip = int(extra.detach().argmax()) - 1
    return good.mean() + (bad - good)[rows == flip].sum() / (2 * n), flip


def training(encoder=encode):
    raw = b.fresh.read(fit.four.PATH)
    assert digest(raw) == fit.LOCK
    x, a, info = encoder(raw["train"])
    flags = h.labels()
    bit = torch.tensor(flags[np.arange(len(a)), a[:, 1]], dtype=torch.long)
    y = torch.tensor(fit.fit.inputs()["train"]["y"]).reshape(256, 64)
    assert torch.all((y == 0) | (y == 1))
    order = (
        np.random.default_rng(151201)
        .permuted(np.tile(np.arange(16), (2, 1)), axis=1)
        .ravel()
    )
    return x, a, info, bit, y, order


def learn(net, cache, train, key, reader=None):
    x, _, info, bit, y, order = train
    w = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    start = perf_counter()
    for i, block in enumerate(order):
        idx = torch.arange(int(block) * 16, int(block + 1) * 16)
        ids = (idx[:, None] * 64 + torch.arange(64)).flatten()
        subset = tuple(v[idx] for v in info)

        def read(j, w=w):
            if reader is not None:
                return reader(net, cache, x, j, w, key)
            return fit.read(net, cache, x, j, w, READ[key])

        with torch.no_grad():
            out = torch.cat([read(j) for j in ids.split(128)])
            if i == 0:
                assert out.abs().max() < 1e-6
        # Differentiate the entire block loss once. Recompute the network
        # in small pieces for the vector-Jacobian product at identical weights.
        out.requires_grad_(True)
        loss, flip = risk(predict(subset, out.view(16, 64, 2)), y[idx], bit[idx])
        grad = torch.autograd.grad(loss, out)[0]
        opt.zero_grad(set_to_none=True)
        for j, g, ref in zip(
            ids.split(128), grad.split(128), out.detach().split(128), strict=True
        ):
            s = read(j)
            torch.testing.assert_close(s.detach(), ref, atol=1e-7, rtol=0)
            s.backward(g)
        assert torch.isfinite(w.grad).all()
        trace.append([int(block), flip, float(loss.detach()), float(w.grad.norm())])
        opt.step()
    assert w.norm() > 0 and torch.isfinite(w).all()
    seconds = perf_counter() - start
    print(key, trace[0], trace[-1], seconds, flush=True)
    return {"matrix": w.detach().tolist(), "trace": trace, "seconds": seconds}


@torch.no_grad()
def infer(net, cache, x, learned):
    signals = {}
    times = {}
    main = torch.tensor(learned["rtm"]["matrix"])
    for k, kind in (READ | ABLATE).items():
        w = torch.tensor(learned[k]["matrix"]) if k in learned else main
        start = perf_counter()
        s = torch.cat(
            [
                fit.read(net, cache, x, j, w, kind)
                for j in torch.arange(fit.N).split(128)
            ]
        )
        times[k] = perf_counter() - start
        signals[k] = s.double().reshape(256, 64, 2).tolist()
        print(k, times[k], flush=True)
    checks = []
    for side in range(2):
        # Include an active site from each eight-history block.
        sites = torch.arange(32) * 512 + 511
        idx = sites + side * fit.N
        q, ref, _, scale = (v[idx] for v in cache[query.PRIMARY])
        mem = query.write.writes(x[idx], main)
        zero = net.full(q, torch.zeros_like(mem))
        full = (net.full(q, mem) - zero) / scale
        target = np.asarray(signals["rtm"]).reshape(-1, 2)[sites, side]
        error = float(np.max(abs(full.numpy() - target)))
        assert (zero - ref).abs().max() <= 1e-8 and error <= 1e-5
        checks.append({"sites": sites.tolist(), "error": error, "full": full.tolist()})
    return signals, times, checks


def run(path, encoder=encode):
    train = training(encoder)
    x, a, info, bit, y, order = train
    spec = {
        "x": digest(x.tolist()),
        "actions": digest(a.tolist()),
        "bits": digest(bit.tolist()),
        "labels": digest(y.tolist()),
        "order": order.tolist(),
        "info": [digest(v.tolist()) for v in info],
    }
    print("inputs", spec, flush=True)
    net = query.write.Query(path)
    before = net.net.ordinary()
    cache, prep = query.prepare(net, x)
    learned = {k: learn(net, cache, train, k) for k in READ}
    data = b.fresh.read(panel.DATA)
    hx, ha, _ = encoder(panel.flatten(data["entries"]))
    hc, hprep = query.prepare(net, hx)
    signals, times, hooks = infer(net, hc, hx, learned)
    assert torch.equal(before, net.net.ordinary()) and list(before.shape) == [6, 248320]
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": 1513,
        "model": fit.fit.qwen.checkpoint.MODEL,
        "revision": fit.fit.qwen.checkpoint.REVISION,
        "train": spec,
        "learned": learned,
        "held": digest(data),
        "x": digest(hx.tolist()),
        "actions": ha.tolist(),
        "ordinary": 0,
        "signals": signals,
        "seconds": times,
        "hooks": hooks,
        "prepare": [prep, hprep],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    assert not PATH.exists()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    doc = run(args.checkpoint)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc))
