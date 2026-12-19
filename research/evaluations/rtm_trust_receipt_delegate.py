"""R1493. Check either source immediately or use the existing sequential policy."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_receipt_scope_fit as old
import torch

scope, fit, h, b, digest = old.scope, old.fit, old.h, old.b, old.digest
PATH = scope.plan.trial.root / "rtm-autoresearch-1493-delegate.json.gz"
LOCK = "af7b97f025e29b949035127a3d0e4fd214f09041b5e6efdada24f497538e314f"
PRIMARY = "delegate"


def scores(c, s):
    assert c.ndim == 2 and c.shape[1] == 2 and c.shape == s.shape
    z = h.actions(c, s)
    return torch.cat((z, torch.zeros_like(z[:, :1])), 1)


def loss(c, s, cost):
    assert cost.shape == (len(c), 3)
    return (cost * torch.softmax(scores(c, s) / 0.5, dim=-1)).sum(-1).mean()


def direct(value):
    a = scope.plan.choose(value.numpy())
    return torch.as_tensor(a, dtype=torch.long)


def choose(value, s):
    # First decision has no access to later values. Only a deferral starts the scan.
    z = scores(value[:, 0], s)
    assert z.isfinite().all()
    branch = z.argmax(1)
    action = torch.stack([torch.zeros_like(branch), branch], 1)
    later = branch == 2
    if later.any():
        action[later] = direct(value[later])
    return branch, action


def costs(value, table):
    t, j = direct(value).T
    return torch.cat((table[:, 0], table[torch.arange(len(t)), t, j, None]), dim=1)


def train(net, cache, x, c, cost, order, kind):
    w = torch.zeros((8, 8), requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.01)
    trace = []
    start = perf_counter()
    for i, ids in enumerate(order):
        optimizer.zero_grad(set_to_none=True)
        s = old.read(net, cache, x, ids, w, kind)
        if not i:
            assert s.abs().max() <= 1e-6
        objective = loss(c[ids], s, cost[ids])
        objective.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        trace.append(float(objective.detach()))
    seconds = perf_counter() - start
    assert w.norm() > 0 and w.isfinite().all()
    print(kind, seconds, trace[0], flush=True)
    return {"matrix": w.detach().tolist(), "trace": trace, "seconds": seconds}


def decide(data, signals):
    raw = b.fresh.read(fit.four.PATH)
    assert digest(raw) == fit.LOCK
    value = torch.tensor(
        scope.plan.split(*[np.array(raw["held"][k]) for k in ("mass", "forecast")])[2]
    )
    np.testing.assert_array_equal(
        value[:, 0].numpy(), data["held"]["scores"]["scope_current"]
    )
    assert set(signals) == set(old.READ | old.ABLATE)
    _, a = choose(value, torch.zeros_like(value[:, 0]))
    assert torch.equal(a, direct(value))
    prior = b.fresh.read(scope.plan.PATH)
    assert a.tolist() == prior["policies"]["off"]["actions"]
    branches, actions = {}, {}
    for name, v in signals.items():
        k = name.replace(old.PRIMARY, PRIMARY)
        first, act = choose(value, torch.tensor(v, dtype=torch.float64))
        branches[k] = first.tolist()
        actions[k] = act.tolist()
    return branches, actions


def run(path):
    ref = b.fresh.read(old.PATH)
    data = b.fresh.read(scope.PATH)
    assert digest(ref) == LOCK and digest(data) == ref["inputs"] == old.LOCK
    x, _ = old.unpack(data["train"])
    _, v, table, _, _ = h.training()
    assert digest(table.tolist()) == ref["responses"]
    np.testing.assert_array_equal(
        v[:, 0].numpy(), data["train"]["scores"]["scope_current"]
    )
    cost = costs(v, table)
    order = torch.tensor(ref["order"])
    net = fit.query.write.Query(path)
    before = net.net.ordinary()
    cache, prep = fit.query.prepare(net, x)
    learned = {
        k: train(net, cache, x, v[:, 0], cost, order, kind)
        for k, kind in old.READ.items()
    }
    hx, hv = old.unpack(data["held"])
    hcache, hprep = fit.query.prepare(net, hx)
    report = old.predict(net, hcache, hx, hv, learned)
    assert (
        report["off"] == 0
        and torch.equal(before, net.net.ordinary())
        and list(before.shape) == [6, 248320]
    )
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    branches, actions = decide(data, report["signals"])
    return {
        "run": 1493,
        "parent": LOCK,
        "inputs": old.LOCK,
        "costs": digest(cost.tolist()),
        "order": digest(ref["order"]),
        "learned": learned,
        "trainPrep": prep,
        "heldPrep": hprep,
        "revision": fit.fit.qwen.checkpoint.REVISION,
        "ordinary": 0,
        **report,
        "first": branches,
        "actions": actions,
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
