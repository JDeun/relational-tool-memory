"""R1461–62. Two shared reads update one four-state belief per request."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_four_states as four
import torch

parent, b, digest = four.parent, four.b, four.digest
model, query, fit = parent.model, parent.query, parent.fit
PATH = four.trial.root / "rtm-autoresearch-1462-coupled.json.gz"
LOCK = "8463a711f4c3763f441da624b7fa4002081972f463154f1cafc1225ec287fbf7"
PRIMARY = "coupled"
READ = {
    PRIMARY: query.PRIMARY,
    "pair_average": query.PRIMARY,
    "pair_mean": query.PRIMARY,
    "pair_permuted": "query_permuted",
    "pair_tangent": "query_linear",
    **{"pair_" + k: k for k in fit.KINDS},
}
ABLATE = {
    "pair_episode": "query_episode",
    "pair_relation": "query_relation",
    "pair_same_linear": "query_same_linear",
    "pair_same_average": query.PRIMARY,
}
N = 16384


def features(data):
    w, p = [np.asarray(data[k]).reshape(-1, 4) for k in ("mass", "forecast")]
    assert (
        w.shape == p.shape == (N, 4) and w.min() >= 0 and p.min() >= 0 and p.max() <= 1
    )
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-12, rtol=0)
    both = []
    for k in (1, 2):
        a, c, q = four.marginal(w, p, k)
        log = (np.log(q) - np.log(w[:, [0, 3 - k]].sum(1))).reshape(256, 64)
        initial = np.log((1 + np.asarray(data["z"])[:, None]) / 2)
        d = np.diff(log, axis=1, prepend=initial)
        x, _, _ = four.p.source.features(d, a.reshape(256, 64), c.reshape(256, 64))
        x[..., 1] = 2 * q.reshape(256, 64) - 1
        both.append(torch.tensor(x.reshape(-1, 8), dtype=torch.float32))
    return torch.cat(both), torch.tensor(w), torch.tensor(p)


def inputs():
    data = b.fresh.read(four.PATH)
    assert digest(data) == LOCK
    train = features(data["train"])
    held = features(data["held"])
    error = 0.0
    for x, ref in zip(held[0].chunk(2), parent.inputs(), strict=True):
        original, _ = parent.features(ref)
        error = max(error, float((x - original).abs().max()))
    assert error <= 1e-6
    print("inputs", error, flush=True)
    return train, held, error


def update(w, s):
    a, c = (4 * torch.tanh(s.double() / 4)).unbind(-1)
    d = torch.stack((torch.zeros_like(a), a, c, a + c), -1)
    mass = w * d.exp()
    return mass / mass.sum(-1, keepdim=True)


def predict(w, p, s, average=False):
    if average:
        a, c = s.unbind(-1)
        zero = torch.zeros_like(a)
        return 0.5 * (
            predict(w, p, torch.stack((a, zero), -1))
            + predict(w, p, torch.stack((zero, c), -1))
        )
    return (p * update(w, s)).sum(-1)


def read(net, cache, x, ids, matrix, kind):
    idx = torch.cat([ids, ids + N])
    out = model.read(net, cache, x[idx], matrix, idx, kind)
    return torch.stack(out.chunk(2), 1)


def optimize(net, cache, data, y, linked, order, key):
    x, w, p = data
    mat = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([mat], lr=0.01)
    trace = []
    start = perf_counter()
    for i, idx in enumerate(order):
        opt.zero_grad(set_to_none=True)
        s = read(net, cache, x, idx, mat, READ[key])
        if not i:
            assert s.abs().max() <= 1e-6
        pred = predict(w[idx], p[idx], s, key == "pair_average")
        ref = (w[idx] * p[idx]).sum(-1)
        loss, g = model.risk(pred, ref, y[idx], linked[idx])
        if key == "pair_mean":
            loss = (pred - y[idx]).square().mean()
        loss.backward()
        assert mat.grad.isfinite().all()
        opt.step()
        trace.append([loss.item(), *g.detach().tolist()])
    elapsed = perf_counter() - start
    assert mat.norm() > 0 and mat.isfinite().all()
    print("learn", key, elapsed, flush=True)
    return {"matrix": mat.detach().tolist(), "trace": trace, "seconds": elapsed}


@torch.no_grad()
def checks(net, cache, data, mat, signals, pred):
    x, w, p = data
    hooks = []
    for side in (0, 1):
        sites = parent.prev.sites(x[side * N : (side + 1) * N])
        idx = torch.tensor(sites) + side * N
        q, ref, _, scale = (a[idx] for a in cache[query.PRIMARY])
        m = query.write.writes(x[idx], mat)
        zero = net.full(q, torch.zeros_like(m))
        full = (net.full(q, m) - zero) / scale
        s = signals[sites].clone()
        s[:, side] = full
        v = predict(w[sites], p[sites], s)
        err = (v - pred[sites]).abs().max().item()
        assert err <= 1e-5 and (zero - ref).abs().max() <= 1e-8
        hooks.append({"sites": sites, "full": v.tolist(), "error": err})
    test = {"off": 0.0, "withdraw": 0.0, "restore": 0.0, "empty": 0.0, "swap": 0.0}
    for ids in torch.arange(N).split(128):
        idx = torch.cat((ids, ids + N))
        state = query.previous.Memory(x[idx])
        state.replace(x[idx], mat)
        mass = w[ids].clone()
        q, ref, _, scale = (a[idx] for a in cache[query.PRIMARY])

        def replay(q, ref, scale, writes):
            signal = (net.read(q, writes.transpose(1, 2).double().tanh()) - ref) / scale
            return torch.stack(signal.chunk(2), 1)

        off = replay(q, ref, scale, torch.zeros_like(state.writes))
        test["off"] = max(
            test["off"],
            (predict(mass, p[ids], off) - (mass * p[ids]).sum(1)).abs().max().item(),
        )
        state.withdraw()
        mass.zero_()
        mass[:, 0] = 1
        test["empty"] = max(test["empty"], state.writes.abs().max().item())
        u, base, _, denom = (a[idx] for a in cache["query_fixed"])
        zero = replay(u, base, denom, state.writes)
        test["withdraw"] = max(
            test["withdraw"],
            (predict(mass, p[ids], zero) - p[ids, 0]).abs().max().item(),
        )
        state.replace(x[idx], mat)
        mass.copy_(w[ids])
        restored = replay(q, ref, scale, state.writes)
        test["restore"] = max(
            test["restore"],
            (predict(mass, p[ids], restored) - pred[ids]).abs().max().item(),
        )
        perm = [0, 2, 1, 3]
        rev = predict(mass[:, perm], p[ids][:, perm], restored.flip(1))
        test["swap"] = max(test["swap"], (rev - pred[ids]).abs().max().item())
    assert max(test.values()) <= 1e-6
    return hooks, test


@torch.no_grad()
def infer(net, cache, data, learned):
    x, w, p = data
    pred, times = {}, {}
    signals = output = None
    main = torch.tensor(learned[PRIMARY]["matrix"])
    for key, kind in (READ | ABLATE).items():
        mat = torch.tensor(learned[key]["matrix"]) if key in READ else main
        start = perf_counter()
        if key == "pair_same_average":
            s = signals
        else:
            s = torch.cat(
                [
                    read(net, cache, x, ids, mat, kind)
                    for ids in torch.arange(N).split(128)
                ]
            )
        y = predict(w, p, s, key in ("pair_average", "pair_same_average"))
        times[key] = perf_counter() - start
        if key == PRIMARY:
            signals = s
            output = y
        assert y.min() >= 0 and y.max() <= 1
        pred[key] = y.tolist()
        print("read", key, times[key], flush=True)
    hooks, test = checks(net, cache, data, main, signals, output)
    return {
        "predictions": pred,
        "signals": signals.tolist(),
        "times": times,
        "hooks": hooks,
        "checks": test,
    }


def run(path):
    train, held, error = inputs()
    doc = fit.inputs()
    flags = model.flags(fit.make(doc["train"])[0])
    y = torch.tensor(doc["train"]["y"], dtype=torch.float64)
    order = torch.tensor(doc["order"])
    assert order.shape == (256, 128) and all(
        torch.equal(r.sort().values, torch.arange(N)) for r in order.reshape(2, -1)
    )
    net = query.write.Query(path)
    before = net.net.ordinary()
    cache, prep = query.prepare(net, train[0])
    learned = {k: optimize(net, cache, train, y, flags, order, k) for k in READ}
    del cache
    table, ref = query.prepare(net, held[0])
    result = infer(net, table, held, learned)
    assert torch.equal(before, net.net.ordinary()) and list(before.shape) == [6, 248320]
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": 1462,
        "primary": PRIMARY,
        "inputs": LOCK,
        "train": fit.LOCK,
        "flags": model.FLAGS,
        "revision": fit.qwen.checkpoint.REVISION,
        "ordinary": 0,
        "shape": list(before.shape),
        "featureError": error,
        "trainReference": prep,
        "heldReference": ref,
        "learned": learned,
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(args.checkpoint)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc), doc["checks"], [r["error"] for r in doc["hooks"]])
