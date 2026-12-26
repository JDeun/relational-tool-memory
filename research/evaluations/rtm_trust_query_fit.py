"""R1448. Train query-sensitive writes only on R1324. No R1347 target access."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_query_write as write
import rtm_trust_shift_grade as grade
import rtm_trust_shift_model as previous
import torch

train, fit, b, digest = previous.train, previous.fit, previous.b, previous.digest
PRIMARY = "query_write"
PATH = fit.data.root / "rtm-autoresearch-1448-query.json.gz"
KINDS = (PRIMARY, "query_linear", "query_fixed", "query_permuted")
OLD = (*fit.KINDS, "attention", "softmax")
BATCH = 128


def prepare(net, x):
    rows = {}
    times = {}
    for kind in (PRIMARY, "query_fixed", "query_permuted"):
        start = perf_counter()
        q = x[:, write.QUERY]
        fixed = kind == "query_fixed"
        if fixed:
            q = torch.zeros_like(q)
        out = [
            net.reference(u, kind == "query_permuted")
            for u in (q[:BATCH] if fixed else q).split(BATCH)
        ]
        ref, g, scale = [torch.cat(z) for z in zip(*out, strict=True)]
        if fixed:
            ref, g, scale = [
                z[:1].expand(len(q), *z.shape[1:]) for z in (ref, g, scale)
            ]
        rows[kind] = (q, ref, g, scale)
        times[kind] = perf_counter() - start
        print("prepare", kind, times[kind], flush=True)
    return rows, times


def score(net, cache, x, w, ids, key):
    source = {"query_no_change": "query_fixed"}.get(
        key, key if key in cache else PRIMARY
    )
    q, ref, g, scale = (v[ids] for v in cache[source])
    m = write.writes(x, w)
    if key in ("query_linear", "query_same_linear"):
        return (g * m).sum((1, 2)) / scale
    if key in ("query_episode", "query_relation"):
        gate = m.new_tensor([key == "query_episode", key == "query_relation"])
        m = m * gate[None, :, None]
    return (net.read(q, m, source == "query_permuted") - ref) / scale


def optimize(net, cache, x, y, order, key):
    w = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    start = perf_counter()
    for i, ids in enumerate(order):
        opt.zero_grad(set_to_none=True)
        s = score(net, cache, x[ids], w, ids, key)
        if i == 0:
            assert s.abs().max() <= 1e-6
        loss = (train.adjust(x[ids], s) - y[ids]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        trace.append(float(loss.detach()))
    assert w.isfinite().all() and w.norm() > 0
    elapsed = perf_counter() - start
    print("fit", key, elapsed, flush=True)
    return {"matrix": w.detach().tolist(), "loss": trace, "seconds": elapsed}


@torch.no_grad()
def hooks(net, x, cache, w, p):
    ids = torch.tensor(
        [
            j * 2048 + k
            for j in range(8)
            for k in (0, int(x[j * 2048 : (j + 1) * 2048, 5].argmax()))
        ]
    )
    q, ref, _, scale = (z[ids] for z in cache[PRIMARY])
    mem = write.writes(x[ids], w)
    full = net.full(q, mem)
    zero = net.full(q, torch.zeros_like(mem))
    y = train.adjust(x[ids], (full - zero) / scale)
    return {
        "ids": ids.tolist(),
        "full": y.tolist(),
        "error": float((y - p[ids]).abs().max()),
        "zero": float((zero - ref).abs().max()),
    }


@torch.no_grad()
def memory(net, x, cache, w, p):
    empty = []
    off = []
    withdrawn = []
    restored = []
    for ids in torch.arange(len(x)).split(BATCH):
        z = x[ids]
        state = previous.Memory(z)
        state.replace(z, w)
        q, ref, _, scale = (v[ids] for v in cache[PRIMARY])

        def read(ctx, mem, q=q, ref=ref, scale=scale):
            return train.adjust(ctx, (net.read(q, mem) - ref) / scale)

        off.append(
            read(z, torch.zeros_like(state.writes.transpose(1, 2), dtype=torch.float64))
        )
        state.withdraw()
        empty.append(state.writes.abs().max())
        # Without a record, the trust, evidence and time-dependent query is cleared.
        u = torch.zeros_like(q)
        neutral = cache["query_fixed"][1][ids]
        signal = net.read(u, state.writes.transpose(1, 2).double()) - neutral
        withdrawn.append(
            train.adjust(state.context, signal / cache["query_fixed"][3][ids])
        )
        state.replace(z, w)
        restored.append(
            read(state.context, state.writes.transpose(1, 2).double().tanh())
        )
    return {
        "off": float(
            (torch.cat(off) - train.adjust(x, torch.zeros(len(x)))).abs().max()
        ),
        "withdraw": float((torch.cat(withdrawn) - (1 + x[:, 3]) / 2).abs().max()),
        "restore": float((torch.cat(restored) - p).abs().max()),
        "empty": float(torch.stack(empty).max()),
    }


def limits(pred):
    out = {}
    p = np.asarray(pred[PRIMARY])
    for k, row in pred.items():
        if k == PRIMARY:
            continue
        c = np.asarray(row)
        out[k] = grade.ceiling(p, c).reshape(2, -1).mean(1).tolist()
    return out


@torch.no_grad()
def predict(net, x, cache, learned):
    main = torch.tensor(learned[PRIMARY]["matrix"])
    mats = {k: torch.tensor(v["matrix"]) for k, v in learned.items()}
    oldcfg, oldw = previous.weights()
    assert oldcfg == train.describe(net.backbone)
    preds = {}
    times = {}
    for k in (
        *KINDS,
        "query_episode",
        "query_relation",
        "query_no_change",
        "query_same_linear",
        *OLD,
    ):
        start = perf_counter()
        rows = []
        for ids in torch.arange(len(x)).split(BATCH):
            if k in OLD:
                s = train.score(net.backbone, k, x[ids], oldw[k])
            else:
                s = score(net, cache, x[ids], mats.get(k, main), ids, k)
            rows.append(train.adjust(x[ids], s))
        p = torch.cat(rows)
        assert p.min() >= 0 and p.max() <= 1
        name = "adjust_" + k if k in OLD else k
        times[name] = perf_counter() - start
        preds[name] = p.tolist()
        print("read", name, times[name], flush=True)
    p = torch.tensor(preds[PRIMARY], dtype=torch.float64)
    return preds, times, hooks(net, x, cache, main, p), memory(net, x, cache, main, p)


def run(path):
    doc = fit.inputs()
    x, _ = fit.make(doc["train"])
    y = torch.tensor(doc["train"]["y"], dtype=x.dtype)
    order = torch.tensor(doc["order"])
    assert order.shape == (256, BATCH) and y.shape == (16384,)
    assert all(
        torch.equal(z.sort().values, torch.arange(len(y))) for z in order.reshape(2, -1)
    )
    start = perf_counter()
    net = write.Query(path)
    setup = perf_counter() - start
    probe = write.probe(net)
    ordinary = net.net.ordinary()
    cache, times = prepare(net, x)
    learned = {k: optimize(net, cache, x, y, order, k) for k in KINDS}
    held, _ = fit.make(doc["held"])
    table, prep = prepare(net, held)
    preds, read, check, tests = predict(net, held, table, learned)
    after = net.net.ordinary()
    same = float((after - ordinary).abs().max())
    assert all(not p.requires_grad and p.grad is None for p in net.block.parameters())
    assert (
        len(preds) == 13
        and same == 0
        and check["error"] <= 1e-5
        and max(tests.values()) <= 1e-6
    )
    return {
        "run": 1448,
        "primary": PRIMARY,
        "source": fit.LOCK,
        "previous": previous.LOCK,
        "revision": fit.qwen.checkpoint.REVISION,
        "prompt": write.PROMPT,
        "probe": probe,
        "ordinary": same,
        "shape": list(after.shape),
        "hooks": check,
        "checks": tests,
        "basis": digest(net.basis.tolist()),
        "learned": learned,
        "predictions": preds,
        "times": {
            "load": setup,
            "trainReference": times,
            "heldReference": prep,
            "read": read,
        },
        "bounds": limits(preds),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    result = run(args.checkpoint)
    b.fresh.write(PATH, result)
    assert b.fresh.read(PATH) == result
    print(
        digest(result),
        result["checks"],
        result["hooks"]["error"],
        result["bounds"],
        flush=True,
    )
