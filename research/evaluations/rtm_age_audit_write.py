"""R1539. Backpropagate through separate intervention and dependence writes."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_age_audit_joint as data
import rtm_trust_local_fit as local
import rtm_trust_query_write as query
import torch

seal = data.seal
PATH = seal.root / "rtm-autoresearch-1539-write.json.gz"
DIRECT = ("linear", "tanh", "bilinear", "conditional")
TRAIN = ("internal", "permuted", "tangent", *DIRECT)
ABLATE = ("episode", "relation", "sameTangent")
BATCH = 128


def encode(before, after):
    a, b = (
        torch.as_tensor(v, dtype=torch.float64).reshape(-1, 2, 4, 2) * 2
        for v in (before, after)
    )
    assert a.shape == b.shape and min(a.min(), b.min()) >= 0
    for t in (a, b):
        torch.testing.assert_close(
            t.sum((2, 3)), torch.ones_like(t[:, :, 0, 0]), atol=1e-10, rtol=0
        )
    current = b[:, 1]

    def signed(t):
        return t[..., 1] - t[..., 0]

    episode = (signed(current) - signed(a[:, 1])) / 2
    relation = (signed(current) - signed(b[:, 0])) / 2
    x = torch.zeros(len(b), 8, dtype=torch.float32)
    for idx, v in zip(query.base.INDICES, (episode, relation), strict=True):
        x[:, list(idx)] = v.float()
    m = current.sum(-1)
    p = current[:, :, 1].sum(-1).clamp(0, 1)
    q = torch.stack(
        [
            2 * p - 1,
            2 * m[:, 1:3].sum(1) - 1,
            2 * m[:, 2:].sum(1) - 1,
            abs(current - a[:, 1]).sum((1, 2)) / 2,
        ],
        1,
    )
    assert q.abs().max() <= 1 + 1e-10 and x.abs().max() <= 1
    return x, q, p


def combine(p, s):
    odds_shift = (2 * s.double().tanh()).exp()
    return p * odds_shift / ((1 - p) + p * odds_shift)


def prepare(net, q, swap=False):
    blocks = [net.reference(u, swap) for u in q.split(BATCH)]
    return tuple(torch.cat(c) for c in zip(*blocks, strict=True))


def score(net, x, q, cache, w, key, ids):
    z = x[ids]
    if key in DIRECT:
        if key == "conditional":
            v = q[ids]
            return ((z @ w).tanh() * torch.cat((torch.ones_like(v), v), 1)).sum(
                1
            ) / 8**0.5
        return local.direct(key, z, w)
    swap = key == "permuted"
    ref, g, scale = (t[ids] for t in cache[swap])
    mem = query.writes(z, w)
    if key in ("tangent", "sameTangent"):
        return (mem * g).sum((1, 2)) / scale
    if key in ("episode", "relation"):
        mem = mem * mem.new_tensor([key == "episode", key == "relation"])[None, :, None]
    return (net.read(q[ids], mem, swap) - ref) / scale


def fit(net, train, cache, y, order, key):
    start = perf_counter()
    x, q, p = train
    w = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    for i, idx in enumerate(order):
        opt.zero_grad(set_to_none=True)
        s = score(net, x, q, cache, w, key, idx)
        if not i:
            assert s.abs().max() < 1e-6
        loss = (combine(p[idx], s) - y[idx]).square().mean()
        loss.backward()
        assert torch.isfinite(w.grad).all()
        trace.append(
            [float(loss.detach()), *[float(v.norm()) for v in w.grad.chunk(2)]]
        )
        opt.step()
    assert all(t.norm() > 0 for t in w.chunk(2))
    elapsed = perf_counter() - start
    print(key, trace[0], trace[-1], elapsed, flush=True)
    return {"matrix": w.detach().tolist(), "trace": trace, "trainSeconds": elapsed}


@torch.no_grad()
def predict(net, held, cache, w, key):
    x, q, p = held
    s = torch.cat(
        [
            score(net, x, q, cache, w, key, ids)
            for ids in torch.arange(len(x)).split(BATCH)
        ]
    )
    assert s.isfinite().all()
    return combine(p, s).reshape(-1, 64), s


@torch.no_grad()
def audit(net, held, cache, w, p, signal, neutral):
    x, q, base = held
    # One maximal joint write in each history, selected without targets.
    mem = query.writes(x, w)
    ix = mem.square().sum((1, 2)).reshape(-1, 64).argmax(1) + torch.arange(128) * 64
    ref, _, scale = (v[ix] for v in cache[False])
    zero = net.full(q[ix], torch.zeros_like(mem[ix]))
    full = (net.full(q[ix], mem[ix]) - zero) / scale
    check = {
        "full": float((full - signal[ix]).abs().max()),
        "zero": float((zero - ref).abs().max()),
    }
    assert max(check.values()) < 1e-5
    off, _ = predict(net, held, cache, torch.zeros_like(w), "internal")
    check["removed"] = float(abs(off.flatten() - base).max())
    bx, bq, bp = neutral
    assert not bx[:, list(query.base.INDICES[0])].any()
    # Revoke the additional answer and reconstruct its query from the retained record.
    old_mem = query.writes(bx, w)
    withdrawn = []
    for j in torch.arange(len(bx)).split(BATCH):
        y = net.read(bq[j], old_mem[j])
        with torch.enable_grad():
            blank, _, norm = net.reference(bq[j], False)
        withdrawn.append((y - blank) / norm)
    diff = torch.cat(withdrawn)
    with torch.enable_grad():
        _, _, scale0 = net.reference(bq[ix], False)
    raw = (
        net.full(bq[ix], old_mem[ix]) - net.full(bq[ix], torch.zeros_like(old_mem[ix]))
    ) / scale0
    check["revokeFull"] = float(abs(raw - diff[ix]).max())
    repeat, _ = predict(net, held, cache, w, "internal")
    check["restore"] = float(abs(p - repeat).max())
    check["first"] = float(abs(p[:, 0] - base[::64]).max())
    assert max(check[k] for k in ("removed", "restore", "first", "revokeFull")) < 1e-6
    return {
        "errors": check,
        "sites": ix.tolist(),
        "fullSignal": full.tolist(),
        "withdrawnDifference": diff.tolist(),
        "withdrawnPrediction": combine(bp, diff).tolist(),
        "withdrawnBase": seal.digest(bp.tolist()),
    }


def run(path, *, network=query.Query):
    rows, y = data.training()
    original = data.b.fresh.read(data.transfer.source.PATH)
    assert seal.digest(original) == data.transfer.source.LOCK
    train = encode(original["held"]["x"], rows)
    items, _, key = seal.load()
    _, pair, base, _ = seal.inputs()
    held = encode(*pair)
    neutral = encode(pair[0], pair[0])
    for inputs, ref in ((held, base[1]), (neutral, base[0])):
        np.testing.assert_allclose(inputs[2].reshape(128, 64), ref, atol=1e-10, rtol=0)
    steps = [c["step"] for e in items for c in e["choices"]]
    mask = (np.arange(64)[None, :] < np.array(steps)[:, None]).ravel()
    for x, z in zip(held, neutral, strict=True):
        assert torch.equal(x[mask], z[mask])
    rng = np.random.default_rng(153901)
    order = torch.tensor(np.stack([rng.permutation(len(y)) for _ in range(2)])).reshape(
        -1, BATCH
    )
    assert order.shape == (192, 128)
    print("verified inputs", key, flush=True)
    torch.set_num_threads(4)
    net = network(path)
    ordinary = net.net.ordinary()
    prepared = {}

    def cache(inputs, part):
        start = perf_counter()
        table = {swap: prepare(net, inputs[1], swap) for swap in (False, True)}
        prepared[part] = perf_counter() - start
        print("cache", part, prepared[part], flush=True)
        return table

    tc = cache(train, "training")
    learned = {k: fit(net, train, tc, y, order, k) for k in TRAIN}
    hc = cache(held, "evaluation")
    signals, forecasts, times = {}, {}, {}
    for k in (*TRAIN, *ABLATE):
        start = perf_counter()
        w = torch.tensor(learned[k if k in TRAIN else "internal"]["matrix"])
        p, s = predict(net, held, hc, w, k)
        times[k] = perf_counter() - start
        forecasts[k] = seal.forecasts.expand(items, p.numpy()).tolist()
        signals[k] = s.tolist()
        print("tested", k, times[k], flush=True)
    main = torch.tensor(learned["internal"]["matrix"])
    signal = torch.tensor(signals["internal"], dtype=torch.float64)
    p = combine(held[2], signal).reshape(128, 64)
    hooks = audit(net, held, hc, main, p, signal, neutral)
    assert torch.equal(ordinary, net.net.ordinary()) and ordinary.shape == (6, 248320)
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": 1539,
        "model": local.qwen.checkpoint.MODEL,
        "revision": local.qwen.checkpoint.REVISION,
        "source": key,
        "training": data.review.INPUTS,
        "targetDigest": seal.digest(y.tolist()),
        "order": seal.digest(order.tolist()),
        "weights": learned,
        "predictions": forecasts,
        "signals": signals,
        "prepare": prepared,
        "seconds": times,
        "hooks": hooks,
        "ordinary": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(parser.parse_args().checkpoint)
    data.b.fresh.write(PATH, doc)
    assert data.b.fresh.read(PATH) == doc
    print(seal.sha(PATH))
