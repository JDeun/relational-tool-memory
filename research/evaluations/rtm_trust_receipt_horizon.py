"""R1484. Optimize the expected full-trajectory Brier cost of a single provenance check."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_one_receipt_limit as limit
import torch

plan = limit.plan
fit, b, digest = plan.fit, plan.b, plan.digest
PATH = plan.trial.root / "rtm-autoresearch-1484-horizon.json.gz"
PRIMARY = "horizon"
READ = {
    PRIMARY: fit.query.PRIMARY,
    "horizon_permuted": "query_permuted",
    "horizon_tangent": "query_linear",
    **{"horizon_" + k: k for k in fit.fit.KINDS},
}
ABLATE = {
    "horizon_episode": "query_episode",
    "horizon_relation": "query_relation",
    "horizon_same_linear": "query_same_linear",
}


def actions(value, s):
    assert s.shape == value.shape and s.shape[-1] == 2
    return torch.log((value.double() + 0.0001) / 0.0051) + 4 * torch.tanh(s.double())


def probabilities(z):
    assert z.ndim == 3 and z.shape[1] > 0 and z.shape[2] == 2
    wait = torch.zeros_like(z[:, :, :1])
    wait[:, -1] = -torch.inf
    policy = torch.softmax(torch.cat((z, wait), 2) / 0.25, 2)
    survive = torch.cat(
        [torch.ones_like(policy[:, :1, 2]), policy[:, :-1, 2].cumprod(1)], 1
    )
    w = survive[..., None] * policy[:, :, :2]
    assert (w.sum((1, 2)) - 1).abs().max() < 1e-10
    return w


def choose(z):
    # Include equality at zero. Compare raw scores before exponentiation.
    assert z.ndim == 3 and z.shape[-1] == 2 and np.isfinite(z).all()
    rows = []
    for path in z:
        for i, v in enumerate(path):
            if max(v) >= 0 or i == len(path) - 1:
                rows.append([i, int(v[1] > v[0])])
                break
    return np.array(rows)


def labels():
    panel = fit.four.p
    data = b.fresh.read(panel.blind.tx.trial.PATH)
    assert digest(data) == panel.blind.LOCK
    audit = panel.source.plan.panel.source.plan.paths.audit
    out = []
    for i, item in enumerate(data["entries"]):
        with panel.blind.tx.trial.fresh.active(item["version"]):
            h, a, known = audit.assignment(i, item)
            signed = audit.signed.study.check.receipts(audit.signed.study.probe, item)
            pair = np.stack([signed[np.arange(32), h, j] for j in (a, 1 - a)], axis=-1)
            np.testing.assert_array_equal(known, pair[:, 0])
            np.testing.assert_array_equal(known, item["matched"])
            out.append(pair)
    flags = np.concatenate(out)
    assert flags.dtype == bool and flags.shape == (256, 2)
    return flags


def training():
    raw = b.fresh.read(fit.four.PATH)
    assert digest(raw) == fit.LOCK
    x, w, p = fit.features(raw["train"])
    base, sides, value = plan.split(
        w.numpy().reshape(256, 64, 4), p.numpy().reshape(256, 64, 4)
    )
    info = fit.fit.inputs()["train"]
    y = np.asarray(info["y"]).reshape(256, 64)
    assert np.isin(y, [0, 1]).all()
    flags = labels()
    np.testing.assert_array_equal(
        flags[:, 0], fit.model.flags(fit.fit.make(info)[0]).numpy()[::64]
    )
    cost = limit.table(y, base, sides, flags)
    order = np.random.default_rng(148401).permuted(
        np.tile(np.arange(256), (2, 1)), axis=1
    )
    for ids in order:
        np.testing.assert_array_equal(np.sort(ids), np.arange(256))
    return (
        x,
        torch.tensor(value),
        torch.tensor(cost),
        torch.tensor(order.reshape(256, 2)),
        flags,
    )


def learn(net, cache, x, value, cost, order, key):
    w = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    start = perf_counter()
    for i, rows in enumerate(order):
        ids = (rows[:, None] * 64 + torch.arange(64)).flatten()
        opt.zero_grad(set_to_none=True)
        s = fit.read(net, cache, x, ids, w, READ[key]).view(2, 64, 2)
        if i == 0:
            assert s.abs().max() <= 1e-6
        z = actions(value[rows], s)
        policy = probabilities(z)
        loss = (cost[rows] * policy).sum((1, 2)).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        trace.append(float(loss.detach()))
    elapsed = perf_counter() - start
    assert w.norm() > 0 and w.isfinite().all()
    print(key, elapsed, trace[0], flush=True)
    return {"matrix": w.detach().tolist(), "trace": trace, "seconds": elapsed}


def train(path):
    x, v, c, order, flags = training()
    print("inputs", digest(flags.tolist()), digest(c.tolist()), flush=True)
    net = fit.query.write.Query(path)
    before = net.net.ordinary()
    cache, prep = fit.query.prepare(net, x)
    learned = {k: learn(net, cache, x, v, c, order, k) for k in READ}
    assert torch.equal(before, net.net.ordinary()) and list(before.shape) == [6, 248320]
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": 1484,
        "primary": PRIMARY,
        "inputs": fit.LOCK,
        "responses": fit.fit.LOCK,
        "revision": fit.fit.qwen.checkpoint.REVISION,
        "flags": flags.tolist(),
        "cost": digest(c.tolist()),
        "order": order.tolist(),
        "learned": learned,
        "reference": prep,
        "shape": list(before.shape),
        "ordinary": 0,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = train(args.checkpoint)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc))
