"""R1496–97. Train the finite difference of the two memory writes within the frozen last block."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_receipt_delegate as gate
import torch

old, fit, b, digest = gate.old, gate.fit, gate.b, gate.digest
query = fit.query
PRIMARY = "joint_write"
TRAIN = (
    PRIMARY,
    "joint_permuted",
    "additive",
    "product",
    "product100",
    "bounded",
    "bounded100",
)
EXTRA = ("same_sum", "same_full", "zero", "no_episode", "no_relation")
LOCK = "f737e1ad08c615b77660f75da9360bc58b679fb550cd5b92f0940fffe130799b"
PATH = gate.scope.plan.trial.root / "rtm-autoresearch-1497-joint-write.json.gz"


def initial():
    return 0.03 * torch.randn(
        (8, 8), generator=torch.Generator().manual_seed(149601), dtype=torch.float32
    )


def terms(f, m):
    episode = m * m.new_tensor([1, 0])[None, :, None]
    relation = m - episode
    return f(m), f(episode), f(relation)


def combine(full, e, r):
    return 100 * ((full - e) - r)


def read(net, cache, x, ids, w, k):
    idx = (ids[:, None] * 2 + torch.arange(2)).flatten()
    z = query.write.base.write(x[idx], w).transpose(1, 2).double()
    if k in TRAIN[3:]:
        if k.startswith("bounded"):
            z = z.tanh()
        value = (z[:, 0] * z[:, 1]).sum(1) / (8**0.5)
        return ((100 if k.endswith("100") else 1) * value).reshape(-1, 2)
    assert k in TRAIN[:3] + EXTRA
    m = z.tanh()
    if k == "zero":
        m = m * 0
    elif k == "no_episode":
        m = m * m.new_tensor([0, 1])[None, :, None]
    elif k == "no_relation":
        m = m * m.new_tensor([1, 0])[None, :, None]
    swap = k == "joint_permuted"
    q, ref, _, scale = (
        v[idx] for v in cache["query_permuted" if swap else query.PRIMARY]
    )
    full, e, r = terms(lambda u: (net.read(q, u, swap) - ref) / scale, m)
    if k in ("additive", "same_sum"):
        # Include all three reads in the backward pass for the equal-compute control.
        signal = e + r + 0 * full
    elif k == "same_full":
        signal = full
    else:
        signal = combine(full, e, r)
    return signal.reshape(-1, 2)


def learn(net, cache, x, c, cost, order, k):
    w = initial().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    start = perf_counter()
    for ids in order:
        opt.zero_grad(set_to_none=True)
        s = read(net, cache, x, ids, w, k)
        loss = gate.loss(c[ids], s, cost[ids])
        loss.backward()
        assert w.grad.isfinite().all()
        trace.append([loss.item(), float(w.grad.norm())])
        opt.step()
    seconds = perf_counter() - start
    assert len(trace) == 256 and trace[0][1] > 0 and torch.isfinite(w).all()
    print(k, seconds, trace[0], flush=True)
    return {"matrix": w.detach().tolist(), "trace": trace, "seconds": seconds}


def values():
    source = b.fresh.read(fit.four.PATH)
    assert digest(source) == fit.LOCK
    raw = source["held"]
    return torch.tensor(
        gate.scope.plan.split(np.array(raw["mass"]), np.array(raw["forecast"]))[2]
    )


def decisions(signals):
    assert set(signals) == set(TRAIN + EXTRA)
    v = values()
    direct = gate.direct(v)
    assert (
        direct.tolist()
        == b.fresh.read(gate.scope.plan.PATH)["policies"]["off"]["actions"]
    )
    first, action = {}, {}
    for k, t in signals.items():
        s = torch.tensor(t, dtype=torch.float64)
        assert s.shape == (256, 2)
        f, a = gate.choose(v, s)
        if k in EXTRA[2:]:
            assert s.abs().max() <= 1e-8 and torch.equal(direct, a)
        first[k], action[k] = f.tolist(), a.tolist()
    return first, action


@torch.no_grad()
def evaluate(net, cache, x, learned):
    signals, times = {}, {}
    w = torch.tensor(learned[PRIMARY]["matrix"])
    for k in TRAIN + EXTRA:
        mat = torch.tensor(learned[k]["matrix"]) if k in TRAIN else w
        start = perf_counter()
        s = torch.cat(
            [read(net, cache, x, ids, mat, k) for ids in torch.arange(256).split(64)]
        )
        times[k] = perf_counter() - start
        signals[k] = s.tolist()
    hooks = []
    for side in (0, 1):
        idx = torch.arange(side, 512, 16)
        q, ref, _, scale = (v[idx] for v in cache[query.PRIMARY])
        m = query.write.writes(x[idx], w)
        empty = net.full(q, torch.zeros_like(m))
        s = combine(
            *terms(
                lambda u, q=q, empty=empty, scale=scale: (
                    (net.full(q, u) - empty) / scale
                ),
                m,
            )
        )
        delta = (
            (s - torch.tensor(signals[PRIMARY], dtype=torch.float64).flatten()[idx])
            .abs()
            .max()
        )
        assert delta <= 1e-5 and (empty - ref).abs().max() <= 1e-8
        hooks.append({"sites": idx.tolist(), "full": s.tolist(), "error": delta.item()})
    first, actions = decisions(signals)
    return {
        "signals": signals,
        "times": times,
        "hooks": hooks,
        "first": first,
        "actions": actions,
    }


def run(path):
    ref = b.fresh.read(gate.PATH)
    assert digest(ref) == LOCK
    data = b.fresh.read(gate.scope.PATH)
    assert digest(data) == ref["inputs"] == old.LOCK
    x, _ = old.unpack(data["train"])
    _, v, table, _, _ = gate.h.training()
    costs = gate.costs(v, table)
    order = torch.tensor(b.fresh.read(old.PATH)["order"])
    assert (
        digest(order.tolist()) == ref["order"]
        and digest(costs.tolist()) == ref["costs"]
    )
    net = query.write.Query(path)
    before = net.net.ordinary()
    cache, prep = query.prepare(net, x)
    learned = {k: learn(net, cache, x, v[:, 0], costs, order, k) for k in TRAIN}
    hx, _ = old.unpack(data["held"])
    held, post = query.prepare(net, hx)
    pred = evaluate(net, held, hx, learned)
    assert torch.equal(before, net.net.ordinary()) and list(before.shape) == [6, 248320]
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": 1497,
        "parent": LOCK,
        "revision": fit.fit.qwen.checkpoint.REVISION,
        "initial": initial().tolist(),
        "trainPrep": prep,
        "heldPrep": post,
        "learned": learned,
        "ordinary": 0,
        **pred,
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
    print(digest(doc), [v["error"] for v in doc["hooks"]])
