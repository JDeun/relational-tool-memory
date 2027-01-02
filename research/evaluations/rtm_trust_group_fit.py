"""R1452–53. Independently vary trust-only routing and group excess risk."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import rtm_trust_local_teacher as teacher
import rtm_trust_query_fit as query
import torch

fit, b, digest = query.fit, query.b, query.digest
PATH = fit.data.root / "rtm-autoresearch-1453-group.json.gz"
FLAGS = "b291e52f637332333a85322b034cfd435b209800ff71ffd44f70939fdfbf0557"
PRIMARY = "group_trust"
READ = {
    PRIMARY: query.PRIMARY,
    "mean_trust": query.PRIMARY,
    "group_tool": query.PRIMARY,
    "group_tangent": "query_linear",
    "group_permuted": "query_permuted",
    **{"group_" + k: k for k in fit.KINDS},
}
ABLATE = {
    "group_episode": "query_episode",
    "group_relation": "query_relation",
    "group_same_linear": "query_same_linear",
}


def risk(pred, ref, target, matched):
    if not (matched.dtype == torch.bool and matched.any() and (~matched).any()):
        raise ValueError("require both groups")
    delta = (pred - target).square() - (ref - target).square()
    g = torch.stack([delta[matched].mean(), delta[~matched].mean()])
    return 0.001 * (torch.logsumexp(g / 0.001, 0) - math.log(2)), g


def flags(x):
    labels = b.fresh.read(teacher.INPUT)
    assert digest(labels) == FLAGS and labels["inputs"] == fit.LOCK
    linked = (
        torch.tensor(labels["flags"], dtype=torch.bool).flatten().repeat_interleave(64)
    )
    expected = (1 + torch.where(linked, x[:, 2], x[:, 3])) / 2
    torch.testing.assert_close(expected, torch.tensor(labels["y"]), rtol=0, atol=1e-7)
    return linked


def forecast(name, x, odds, s):
    if name == "group_tool":
        return query.train.adjust(x, s)
    return fit.predict(x, odds, s)


def read(net, cache, x, w, ids, kind):
    if kind in fit.KINDS:
        return fit.direct(kind, x, w)
    return query.score(net, cache, x, w, ids, kind)


def optimize(net, cache, x, odds, y, linked, order, key):
    w = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    start = perf_counter()
    for i, idx in enumerate(order):
        opt.zero_grad(set_to_none=True)
        a, o = x[idx], odds[idx]
        s = read(net, cache, a, w, idx, READ[key])
        if i == 0:
            assert s.abs().max() <= 1e-6
        p = forecast(key, a, o, s)
        ref = forecast(key, a, o, torch.zeros_like(s))
        loss, g = risk(p, ref, y[idx], linked[idx])
        if key == "mean_trust":
            loss = (p - y[idx]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        trace.append([loss.item(), *g.detach().tolist()])
    elapsed = perf_counter() - start
    assert w.isfinite().all() and w.norm() > 0
    print("fit", key, elapsed, flush=True)
    return {"matrix": w.detach().tolist(), "trace": trace, "seconds": elapsed}


@torch.no_grad()
def checks(net, cache, x, odds, w, p):
    ids = torch.tensor(
        [
            j * 2048 + k
            for j in range(8)
            for k in (0, int(x[j * 2048 : (j + 1) * 2048, 5].argmax()))
        ]
    )
    q, ref, _, scale = (v[ids] for v in cache[query.PRIMARY])
    mem = query.write.writes(x[ids], w)
    full = net.full(q, mem)
    zero = net.full(q, torch.zeros_like(mem))
    v = fit.predict(x[ids], odds[ids], (full - zero) / scale)
    hook = {
        "ids": ids.tolist(),
        "full": v.tolist(),
        "error": (v - p[ids]).abs().max().item(),
        "zero": (zero - ref).abs().max().item(),
    }
    assert hook["error"] <= 1e-5 and hook["zero"] <= 1e-8
    errors = {k: 0.0 for k in ("off", "empty", "withdraw", "restore")}
    for idx in torch.arange(len(x)).split(query.BATCH):
        z, o = x[idx], odds[idx]
        q, ref, _, scale = (v[idx] for v in cache[query.PRIMARY])
        state = query.previous.Memory(z)
        state.replace(z, w)
        off = fit.predict(
            z,
            o,
            (net.read(q, torch.zeros_like(mem[:1]).expand(len(z), -1, -1)) - ref)
            / scale,
        )
        state.withdraw()
        empty = state.writes.abs()
        errors["empty"] = max(errors["empty"], empty.max().item())
        u, neutral, _, denom = (t[idx] for t in cache["query_fixed"])
        s = (net.read(u, state.writes.transpose(1, 2).double()) - neutral) / denom
        withdrawn = fit.predict(state.context, torch.zeros_like(o), s)
        state.replace(z, w)
        s = (net.read(q, state.writes.transpose(1, 2).double().tanh()) - ref) / scale
        restored = fit.predict(state.context, o, s)
        for name, delta in (
            ("off", off - fit.predict(z, o, torch.zeros_like(o))),
            ("withdraw", withdrawn - (1 + z[:, 3]) / 2),
            ("restore", restored - p[idx]),
        ):
            errors[name] = max(errors[name], delta.abs().max().item())
    assert max(errors.values()) <= 1e-6
    return hook, errors


@torch.no_grad()
def predict(net, cache, x, odds, learned):
    pred, times = {}, {}
    main = torch.tensor(learned[PRIMARY]["matrix"])
    for key, kind in (READ | ABLATE).items():
        w = torch.tensor(learned[key]["matrix"]) if key in READ else main
        start = perf_counter()
        values = []
        for ids in torch.arange(len(x)).split(query.BATCH):
            s = read(net, cache, x[ids], w, ids, kind)
            values.append(forecast(key, x[ids], odds[ids], s))
        p = torch.cat(values)
        times[key] = perf_counter() - start
        assert p.min() >= 0 and p.max() <= 1
        pred[key] = p.tolist()
        print("read", key, times[key], flush=True)
    hook, err = checks(
        net, cache, x, odds, main, torch.tensor(pred[PRIMARY], dtype=torch.float64)
    )
    return pred, times, hook, err


def run(path):
    doc = fit.inputs()
    x, o = fit.make(doc["train"])
    linked = flags(x)
    y = torch.tensor(doc["train"]["y"], dtype=x.dtype)
    order = torch.tensor(doc["order"])
    assert order.shape == (256, 128) and y.shape == linked.shape == (16384,)
    assert all(
        torch.equal(u.sort().values, torch.arange(len(y))) for u in order.reshape(2, -1)
    )
    start = perf_counter()
    net = query.write.Query(path)
    load = perf_counter() - start
    probe = query.write.probe(net)
    before = net.net.ordinary()
    cache, prep = query.prepare(net, x)
    learned = {k: optimize(net, cache, x, o, y, linked, order, k) for k in READ}
    held, odds = fit.make(doc["held"])
    table, ref = query.prepare(net, held)
    pred, times, hook, err = predict(net, table, held, odds, learned)
    after = net.net.ordinary()
    assert torch.equal(before, after)
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": 1453,
        "primary": PRIMARY,
        "source": fit.LOCK,
        "labels": FLAGS,
        "probe": probe,
        "basis": digest(net.basis.tolist()),
        "shape": list(after.shape),
        "ordinary": 0,
        "revision": fit.qwen.checkpoint.REVISION,
        "prompt": query.write.PROMPT,
        "learned": learned,
        "predictions": pred,
        "hooks": hook,
        "checks": err,
        "times": {
            "load": load,
            "trainReference": prep,
            "heldReference": ref,
            "read": times,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(args.checkpoint)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc), doc["checks"], doc["hooks"]["error"])
