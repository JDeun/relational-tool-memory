"""R1547. Learn the trust in a received confirmation inside the final Qwen block."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_age_audit_channel_score as score
import rtm_age_audit_write as w
import torch

seal = w.seal
channel = score.channel
PATH = seal.root / "rtm-autoresearch-1547-trust.json.gz"
SOURCE = "d2e41684b65cf004e3e91222f3eeffd65ec7f4eaf05f3dd8c2e121c8cd622c58"


def encode(block):
    p, answers, pi, t = (
        torch.tensor(block[k], dtype=torch.float64 if k != "steps" else torch.long)
        for k in ("baseline", "answers", "pi", "steps")
    )
    n = len(p)
    assert p.shape == (n, 64) and answers.shape == pi.shape == (n, 64, 2)
    assert 0 < pi.min() and pi.max() < 1
    slot = torch.arange(n)

    def arrival(z):
        return z[slot, t][:, None].expand_as(z)

    age = torch.arange(64)[None, :] - t[:, None]
    active = age[:, :, None] >= 0
    odds = pi.logit()
    a = answers * 2 - 1
    v = answers - answers.flip(-1)
    first = torch.stack(
        [
            2 * arrival(pi) - 1,
            arrival(a),
            arrival(a.flip(-1)),
            torch.tensor([-1.0, 1.0], dtype=pi.dtype).expand_as(pi),
        ],
        -1,
    )
    rel = torch.stack([2 * pi - 1, ((odds - arrival(odds)) / 4).tanh(), v, v.abs()], -1)
    x = torch.zeros(n, 64, 2, 8, dtype=torch.float32)
    for ids, values in zip(w.query.base.INDICES, (first, rel), strict=True):
        x[..., list(ids)] = torch.where(active[..., None], values, 0.0).float()
    weight = channel.reliability(pi)
    query = torch.stack(
        [2 * weight - 1, a, a.flip(-1), (age / 63.0).double()[..., None].expand_as(pi)],
        -1,
    )
    query = torch.where(active[..., None], query, 0.0)
    assert x.abs().max() <= 1 and query.abs().max() <= 1
    return x.flatten(0, 2), query.flatten(0, 2), weight, answers


def training(doc):
    block = doc["train"]
    prior = seal.review.trial.prev
    _, _, _, plans, _ = prior.load()
    raw = seal.b.fresh.read(prior.signed.RAW)
    pick = plans["immediate"][0].argmax(1)
    idx = np.r_[
        np.arange(128).reshape(2, 2, 4, 8).transpose(0, 2, 3, 1).flatten(),
        np.arange(128, 192),
    ]
    steps = plans["immediate"][1][np.arange(len(pick)), pick][idx]
    np.testing.assert_array_equal(steps, block["steps"])
    bits = np.asarray(
        [e["replies"][k] for e, k in zip(raw["entries"], pick, strict=True)]
    )[idx]
    rows, y = w.data.training()
    actual = score.orient(np.asarray(block["answers"]), bits)[..., 0]
    np.testing.assert_allclose(
        actual,
        w.data.masses(rows)[:, :, 1].sum(1).numpy().reshape(192, 64),
        atol=1e-10,
        rtol=0,
    )
    assert doc["trainingSource"] == seal.review.INPUTS
    rng = np.random.default_rng(154701)
    order = torch.tensor(np.stack([rng.permutation(len(y)) for _ in range(2)])).reshape(
        -1, 64
    )
    assert order.shape == (384, 64)
    return encode(block), torch.tensor(bits, dtype=torch.long), y, order


def combine(prob, a, s):
    q = w.combine(prob, s.reshape_as(prob))
    return q * a + (1 - q) * a.flip(-1), q


def objective(pred, truth, bits):
    assert truth.shape in ((len(pred),), pred.shape)
    loss = (pred - (truth[:, None] if truth.ndim == 1 else truth)).square()
    rows = torch.arange(len(bits))
    return (
        (1 - channel.EPS) * loss[rows, bits] + channel.EPS * loss[rows, 1 - bits]
    ).mean()


def fit(net, train, cache, key, mixer=combine):
    (x, q, prob, a), bits, y, order = train
    mat = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([mat], lr=0.01)
    trace = []
    start = perf_counter()
    for i, ids in enumerate(order):
        opt.zero_grad(set_to_none=True)
        index = (ids[:, None] * 2 + torch.arange(2)).flatten()
        s = w.score(net, x, q, cache, mat, key, index)
        if not i:
            assert s.abs().max() <= 1e-6
        p, _ = mixer(prob.view(-1, 2)[ids], a.flatten(0, 1)[ids], s)
        loss = objective(p, y[ids], bits[ids // 64])
        loss.backward()
        assert mat.grad.isfinite().all()
        trace.append(
            [float(loss.detach()), *[float(z.norm()) for z in mat.grad.chunk(2)]]
        )
        opt.step()
    assert all(z.norm() > 0 for z in mat.chunk(2))
    elapsed = perf_counter() - start
    print(key, trace[0], trace[-1], elapsed, flush=True)
    return {"matrix": mat.detach().tolist(), "trace": trace, "seconds": elapsed}


@torch.no_grad()
def prediction(net, inputs, cache, mat, key, mixer=combine):
    x, q, prob, a = inputs
    raw = torch.cat(
        [
            w.score(net, x, q, cache, mat, key, j)
            for j in torch.arange(len(x)).split(128)
        ]
    )
    assert raw.isfinite().all()
    return (*mixer(prob, a, raw), raw)


@torch.no_grad()
def hooks(net, inputs, cache, mat, steps, raw):
    x, q, _, _ = inputs
    ids = (torch.arange(128) * 64 + torch.tensor(steps)) * 2
    indices = (ids[:, None] + torch.arange(2)).ravel()
    errors = {}
    # A block always has both possible receipts of the same 64 histories.
    for k, idx in enumerate(indices.split(128)):
        ctx = q[idx]
        ref, _, scale = (z[idx] for z in cache[False])
        mem = w.query.writes(x[idx], mat)
        stored = mem.clone()

        def check(key, actual, wanted, k=k):
            errors[str(k) + "_" + key] = float(abs(actual - wanted).max())

        check("full", (net.full(ctx, stored) - ref) / scale, raw[idx])
        stored.zero_()
        check("off", (net.full(ctx, stored) - ref) / scale, torch.zeros_like(ref))
        blank = torch.zeros_like(ctx)
        check(
            "withdraw", net.full(blank, stored), net.read(blank, torch.zeros_like(mem))
        )
        stored.copy_(mem)
        check("restored", (net.read(ctx, stored) - ref) / scale, raw[idx])
    assert all(v <= (1e-5 if k.endswith("_full") else 1e-6) for k, v in errors.items())
    return errors


def check_prefix(raw, pre, enabled):
    pair = raw.reshape(128, 64, 2)
    if enabled:
        assert pair[:, 0].abs().max() <= 1e-6
        torch.testing.assert_close(
            pair[:, :, 0][pre], pair[:, :, 1][pre], atol=1e-8, rtol=0
        )
    else:
        assert pair[pre].abs().max() <= 1e-6


def run(path, mixer=combine, run_id=1547, transform=None, targets=None):
    doc = score.stress.study.read(channel.PATH, SOURCE)
    train = training(doc)
    held = encode(doc["held"])
    if transform is not None:
        train = (transform(train[0], "train", doc["train"]), *train[1:])
        held = transform(held, "held", doc["held"])
    if targets is not None:
        changed = targets(train[2])
        assert changed.shape == (len(train[2]), 2)
        train = (train[0], train[1], changed, train[3])
    torch.set_num_threads(4)
    net = w.query.Query(path)
    before = net.net.ordinary()
    timing = {}

    def prepare(inputs, k):
        start = perf_counter()
        out = {swap: w.prepare(net, inputs[1], swap) for swap in (False, True)}
        timing[k] = perf_counter() - start
        print(k, timing[k], flush=True)
        return out

    cache = prepare(train[0], "train")
    weights = {k: fit(net, train, cache, k, mixer) for k in w.TRAIN}
    hc = prepare(held, "held")
    pred, belief, time, raw = {}, {}, {}, {}
    for k in (*w.TRAIN, *w.ABLATE):
        mat = torch.tensor(weights[k if k in w.TRAIN else "internal"]["matrix"])
        start = perf_counter()
        p, q, s = prediction(net, held, hc, mat, k, mixer)
        time[k] = perf_counter() - start
        raw[k] = s.tolist()
        pred[k] = p.tolist()
        belief[k] = q.tolist()
        print("predict", k, time[k], flush=True)
    pre = torch.arange(64)[None, :] < torch.tensor(doc["held"]["steps"])[:, None]
    for v in raw.values():
        check_prefix(torch.tensor(v, dtype=torch.float64), pre, run_id in (1561, 1566))
    main = torch.tensor(weights["internal"]["matrix"])
    check = hooks(
        net,
        held,
        hc,
        main,
        doc["held"]["steps"],
        torch.tensor(raw["internal"], dtype=torch.float64),
    )
    if run_id in (1561, 1566):
        before_steps = [max(0, t - 1) for t in doc["held"]["steps"]]
        early = hooks(
            net,
            held,
            hc,
            main,
            before_steps,
            torch.tensor(raw["internal"], dtype=torch.float64),
        )
        check.update({"prefix_" + k: v for k, v in early.items()})
    off = prediction(net, held, hc, torch.zeros_like(main), "internal", mixer)[0]
    np.testing.assert_allclose(
        off.numpy(), doc["held"]["predictions"]["revised"], atol=1e-6, rtol=0
    )
    assert before.shape == (6, 248320) and torch.equal(before, net.net.ordinary())
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": run_id,
        "channel": SOURCE,
        "model": w.local.qwen.checkpoint.MODEL,
        "revision": w.local.qwen.checkpoint.REVISION,
        "ordinary": 0,
        "order": seal.digest(train[3].tolist()),
        "trainingBits": seal.digest(train[1].tolist()),
        "targets": seal.digest(train[2].tolist()),
        "weights": weights,
        "signals": raw,
        "predictions": pred,
        "belief": belief,
        "off": off.tolist(),
        "prepare": timing,
        "seconds": time,
        "checks": check,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(parser.parse_args().checkpoint)
    seal.b.fresh.write(PATH, doc)
    assert seal.b.fresh.read(PATH) == doc
    print(seal.sha(PATH))
