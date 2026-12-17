"""R1490. Learn an immediate two-record decision from prior scope and first-request evidence."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_receipt_scope as scope
import torch

h, fit, b, digest = scope.h, scope.fit, scope.b, scope.digest
PRIMARY = "scope"
READ = {k.replace("horizon", PRIMARY): v for k, v in h.READ.items()}
ABLATE = {k.replace("horizon", PRIMARY): v for k, v in h.ABLATE.items()}
PATH = scope.plan.trial.root / "rtm-autoresearch-1490-scope.json.gz"
LOCK = "d7e788c10081b7eae58d7092a32f7300cdbb9ffc2b0ba153ab7614cd5348fe6f"


def score(base, s):
    assert base.shape == s.shape and s.shape[-1] == 2
    return torch.log1p(base.double() / scope.EPS) + 4 * torch.tanh(s.double())


def loss(base, s, cost):
    return (cost * torch.softmax(score(base, s) / 0.5, dim=-1)).sum(-1).mean()


def unpack(part):
    x = torch.tensor(part["x"], dtype=torch.float32)
    base = torch.tensor(part["scores"]["scope_off"], dtype=torch.float64)
    assert x.shape == (256, 2, 8) and x.abs().max() <= 1
    assert base.shape == (256, 2) and base.min() >= 0 and torch.isfinite(base).all()
    return x.flatten(0, 1), base


def read(net, cache, x, ids, w, kind):
    idx = (ids[:, None] * 2 + torch.arange(2)).flatten()
    return fit.model.read(net, cache, x[idx], w, idx, kind).view(-1, 2)


def train(net, cache, x, base, cost, order, kind):
    w = torch.zeros((8, 8), requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.01)
    trace = []
    start = perf_counter()
    for i, ids in enumerate(order):
        optimizer.zero_grad(set_to_none=True)
        s = read(net, cache, x, ids, w, kind)
        if not i:
            assert s.abs().max() <= 1e-6
        objective = loss(base[ids], s, cost[ids])
        objective.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        trace.append(float(objective.detach()))
    seconds = perf_counter() - start
    print(kind, seconds, trace[0], flush=True)
    assert w.norm() > 0 and torch.isfinite(w).all()
    return {"seconds": seconds, "trace": trace, "matrix": w.detach().tolist()}


def decisions(part, signals):
    _, base = unpack(part)
    assert set(signals) == set(READ | ABLATE)
    rows = {k: np.asarray(v) for k, v in part["scores"].items()}
    for key, s in signals.items():
        v = score(base, torch.tensor(s, dtype=torch.float64))
        assert torch.isfinite(v).all()
        rows[key] = v.numpy()
    return {
        key: np.stack((np.zeros(256, int), v.argmax(-1)), axis=-1).tolist()
        for key, v in rows.items()
    }


@torch.no_grad()
def predict(net, cache, x, base, learned):
    signs, times = {}, {}
    w = torch.tensor(learned[PRIMARY]["matrix"])
    for key, kind in (READ | ABLATE).items():
        mat = torch.tensor(learned[key]["matrix"]) if key in READ else w
        start = perf_counter()
        s = torch.cat(
            [read(net, cache, x, ids, mat, kind) for ids in torch.arange(256).split(64)]
        )
        times[key] = perf_counter() - start
        signs[key] = s.double().tolist()
    test = torch.tensor(signs[PRIMARY], dtype=torch.float64)
    q, ref, _, scale = cache[fit.query.PRIMARY]
    empty = read(
        net, cache, x, torch.arange(256), torch.zeros_like(w), fit.query.PRIMARY
    )
    err = float(empty.abs().max())
    assert err <= 1e-6
    torch.testing.assert_close(score(base, empty).argmax(1), base.argmax(1))
    hooks = []
    for j in (0, 1):
        ids = torch.arange(j, 512, 16)
        m = fit.query.write.writes(x[ids], w)
        zero = net.full(q[ids], torch.zeros_like(m))
        out = (net.full(q[ids], m) - zero) / scale[ids]
        e = float(abs(out - test.flatten()[ids]).max())
        assert e <= 1e-5 and abs(zero - ref[ids]).max() <= 1e-8
        hooks.append({"sites": ids.tolist(), "error": e, "values": out.tolist()})
    return {"signals": signs, "times": times, "hooks": hooks, "off": err}


def run(path):
    raw = b.fresh.read(scope.PATH)
    assert digest(raw) == LOCK and raw["parent"] == fit.LOCK
    x, base = unpack(raw["train"])
    _, _, cost, _, _ = h.training()
    assert cost.shape == (256, 64, 2)
    prior = b.fresh.read(h.PATH)
    assert (
        digest(prior)
        == "c92069c08d4d491f553a9c9c8640f351f32affdc6d891912f4658826b1fe87ed"
        and digest(cost.tolist()) == prior["cost"]
    )
    order = np.random.default_rng(149001).permuted(
        np.tile(np.arange(256), (8, 1)), axis=1
    )
    for row in order:
        np.testing.assert_array_equal(np.sort(row), np.arange(256))
    order = torch.tensor(order.reshape(256, 8))
    net = fit.query.write.Query(path)
    before = net.net.ordinary()
    cache, prep = fit.query.prepare(net, x)
    learned = {
        k: train(net, cache, x, base, cost[:, 0], order, kind)
        for k, kind in READ.items()
    }
    hx, hv = unpack(raw["held"])
    hcache, hprep = fit.query.prepare(net, hx)
    report = predict(net, hcache, hx, hv, learned)
    assert torch.equal(net.net.ordinary(), before) and list(before.shape) == [6, 248320]
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": 1490,
        "inputs": LOCK,
        "responses": prior["cost"],
        "order": order.tolist(),
        "learned": learned,
        "trainPrep": prep,
        "heldPrep": hprep,
        "ordinary": 0,
        "revision": fit.fit.qwen.checkpoint.REVISION,
        **report,
        "actions": decisions(raw["held"], report["signals"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(p.parse_args().checkpoint)
    b.fresh.write(PATH, doc)
    assert doc == b.fresh.read(PATH)
    print(digest(doc), doc["off"], [t["error"] for t in doc["hooks"]])
