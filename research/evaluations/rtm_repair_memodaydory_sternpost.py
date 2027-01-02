"""STERNPOST. Learn the signed write and read jointly through the final slot."""

import math
from itertools import product
from types import SimpleNamespace

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_grommet_law as law
import rtm_repair_memodaydory_grommet_read as r
import rtm_repair_memodaydory_gunport as gun
import rtm_repair_memodaydory_gunport_read as rd
import torch
from rtm_repair_memodaydory_model import unit
from torch.nn import functional as F

SEEDS = range(1523101, 1523109)
STEPS = 64
KINDS = ("internal", "frozenWrite", "emptyTrain", "mlpDirect", "outProduct")
CONTROLS = ("off", "frozenWrite", "mlpDirect", "emptyTrain")


def differentiable(net, cache, slots):
    """Read one replacement slot per row, leaving the original cache reusable."""
    if slots.ndim != 2 or slots.shape[0] != cache.state.shape[0]:
        raise ValueError("Expected one slot per cached row")
    u, packed, decay, beta = r.cache._project(net, slots)
    windows = torch.cat((cache.tail, packed[:, None]), dim=1).transpose(1, 2)
    v, key, q = r.cache._parts(net, windows)
    b, m, n, f = v.shape
    h, d = q.shape[-2:]
    state = cache.state * decay.exp()[..., None, None]
    gates = beta.reshape(b, m, n, 1)
    for j in range(m):
        k = key[:, j, :, :, None]
        delta = gates[:, j] * (v[:, j] - (state * k).sum(-2))
        state = state + k * delta.unsqueeze(-2)
    query = unit(q).repeat_interleave(n // h, dim=-2)
    read = (state * query[..., None]).sum(-2) / math.sqrt(d)
    gated = read.reshape(b, n * f) * F.silu(net.linear(r.cache._MIX + "z_proj", u))
    groups = net.norm(gated.reshape(b, h, -1)).reshape(b, n * f)
    return slots + net.linear(
        r.cache._MIX + "out_proj", groups * net.w[r.cache._MIX + "norm.weight"]
    )


def prior():
    w = torch.zeros(49, dtype=torch.float64)
    w[:16] = 0.1 * torch.cos(torch.arange(1, 17, dtype=w.dtype))
    w[36:40] = 1.0
    return w


def slot(x, w):
    return x + torch.tanh(x @ w[:16].reshape(8, 2)) @ w[16:32].reshape(2, 8)


def value(z, extra, w):
    return w[48] + z @ w[32:40] + extra @ w[40:48]


def read(q, w):
    return value(q.xp, q.hp - q.xp, w)


def forward(net, state, clean, x, w, kind):
    z = x if kind == "frozenWrite" else slot(x, w)
    if kind == "mlpDirect":
        extra = torch.tanh(z)
    elif kind == "outProduct":
        extra = z * clean
    elif kind in ("internal", "emptyTrain", "frozenWrite"):
        extra = differentiable(net, state, z) - z
    else:
        raise ValueError(kind)
    return value(z, extra, w)


@torch.enable_grad()
def learn(net, state, clean, x, y, kind):
    base = prior()
    theta = base.clone().requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.02, foreach=False)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        pred = forward(net, state, clean, x, theta, kind)
        loss = (pred - y).square().mean() + 0.001 * (theta - base).square().sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        w = theta.detach().clone()
        mse = float((forward(net, state, clean, x, w, kind) - y).square().mean())
        if not math.isfinite(mse):
            raise ArithmeticError("Divergent training")
        stats = {
            "trainMSE": mse,
            "changed": float((w - base).norm()),
            "writeChange": 0.0
            if kind == "frozenWrite"
            else float((slot(x, w) - x).square().mean().sqrt()),
            "extraNorm": float(w[40:48].norm()),
        }
    return w, stats


def heads(net, prefixes, batches, y):
    x = torch.cat([b.pair.xp for b in batches]).flatten(0, 1)
    clean = torch.cat([b.clean for b in batches]).flatten(0, 1)
    states = r.cache.Cache(
        *(
            torch.cat(values)
            for values in zip(*(p.state for p in prefixes), strict=True)
        )
    )
    zero = r.cache.Cache(*(torch.zeros_like(a) for a in states))
    stats, params = {}, {}
    for k in KINDS:
        cache = zero if k == "emptyTrain" else states
        params[k], stats[k] = learn(net, cache, clean, x, y.flatten(), k)
    return (rd.heads(batches, y), params), stats


def finish(net, prefix, x):
    return r.cache.finish(net, prefix.state, x.flatten(0, 1)).reshape_as(x)


def adapted(net, prefix, mass, table, w):
    z, zm = (slot(cw.memory(mass, t), w) for t in (table, -table))
    return r.Pair(
        table,
        mass[:, None].expand_as(table),
        z,
        zm,
        finish(net, prefix, z),
        finish(net, prefix, zm),
    )


def predict(net, v, prefix, empty, probs, estimate, table, weights):
    standard, params = weights
    batch = rd.inputs(net, v, prefix, empty, probs.joint, table)
    raw, pred, err = rd.predict(net, v, batch, probs, estimate, standard)
    for k in ("internal", "removed", "reversed", "noWrite"):
        pred["old_" + k] = pred.pop(k)
    w = params["internal"]
    q = adapted(net, prefix, probs.joint, table, w)
    rec, gap = rd.recurrent(net, v, q)
    pred["internal"] = read(rec, w)
    pred["triangle"] = read(q, w)
    pred["reversed"] = value(rec.xm, rec.hm - rec.xm, w)
    pred["removed"] = w[48].expand_as(pred["internal"])
    pred["noWrite"] = value(batch.token, batch.clean - batch.token, w)
    pred["off"] = read(raw, w)
    pred["emptyFixed"] = value(q.xp, finish(net, empty, q.xp) - q.xp, w)
    err = max(err, gap, cw.c.equal_scores(pred["internal"], pred["triangle"]))
    for k, theta in params.items():
        cache = empty if k == "emptyTrain" else prefix
        z = forward(
            net, cache.state, batch.clean.flatten(0, 1), raw.xp.flatten(0, 1), theta, k
        ).reshape_as(pred["internal"])
        if k == "internal":
            err = max(err, cw.c.equal_scores(pred[k], z))
        else:
            pred[k] = z
    if not all(
        t.shape == table.shape[:2] and t.isfinite().all() for t in pred.values()
    ):
        raise ArithmeticError("Bad predictions")
    return q, pred, err


def replay(net, v, prefix, e, probs, w, start, end):
    def rebuild(history):
        t = cw.infer(history)[v.tools]
        pair = adapted(net, prefix, probs.joint, t, w)
        return (*pair, read(pair, w))

    before = (*start[0], start[1]["triangle"])
    after = (*end[0], end[1]["triangle"])
    snapshots = [x.clone() for x in prefix.state]
    changes = {}
    visits = torch.zeros_like(before[-1], dtype=torch.long)
    for i, m in product(range(8), range(2)):
        scope = (v.tools[:, None] == i) & (torch.arange(2) == m)
        visits += scope
        history = cw.replace(e, i, m)
        new, undo, redo = rebuild(history), rebuild(e.original), rebuild(history)
        changed = (new[0] != before[0]).any(2)
        if (changed & ~scope).any() or not scope.any():
            raise ArithmeticError("Bad scope")
        row = {"scope": int(scope.sum())}
        for key, a, b, c, d, f in zip(
            (*r.Pair._fields, "score"), before, new, undo, redo, after, strict=True
        ):
            if not (
                cw.b.identical(a, c)
                and cw.b.identical(b, d)
                and cw.b.identical(b[scope], f[scope])
                and cw.b.identical(a[~changed], b[~changed])
            ):
                raise ArithmeticError("Evidence restoration failed")
            row[key] = int(
                (a[scope] != b[scope]).reshape(int(scope.sum()), -1).any(1).sum()
            )
        if row["mass"]:
            raise ArithmeticError("Changed probability on relation update")
        row["answers"] = int(((before[-1] > 0) != (new[-1] > 0)).sum())
        changes[f"{i}-{m}"] = row
    if not (visits == 1).all() or not all(
        cw.b.identical(a, b) for a, b in zip(snapshots, prefix.state, strict=True)
    ):
        raise ArithmeticError("Prefix changed or missing coverage")
    return changes


def run(net, v, empty, estimate, weights):
    e = cw.evidence(v)
    prefix = r.prepare(net, v)
    probs = r.transport(estimate)
    start, end = (
        predict(net, v, prefix, empty, probs, estimate, cw.infer(h)[v.tools], weights)
        for h in (e.original, e.measured)
    )
    updates = replay(net, v, prefix, e, probs, weights[1]["internal"], start, end)
    return probs, e, start, end, updates


def trial(seed):
    cfg, w, _ = cw.fixture(seed)
    net = cw.Dory(cfg, w, cw.recurrent)
    train, valid = (law.scene(seed, s, ordinary=True) for s in (0, 1))
    example = next(iter(train.values()))
    empty = r.prepare(net, SimpleNamespace(x=torch.zeros_like(example.x)))
    e = law.fit(train, valid, law.evidence(seed, 0), law.evidence(seed, 1))[4]
    held = {k: r.cut(z, slice(len(train[k].x), None)) for k, z in e.items()}
    batches, y = rd.training(net, train, e, empty)
    prefixes = []
    for v in train.values():
        prefixes.extend([r.prepare(net, v)] * 2)
    if not all(
        torch.equal(p.clean, b.clean) for p, b in zip(prefixes, batches, strict=True)
    ):
        raise ArithmeticError("Mismatched training prefixes")
    weights, stats = heads(net, prefixes, batches, y)
    records = {k: run(net, v, empty, held[k], weights) for k, v in valid.items()}
    return valid, records, stats


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return gun.evaluate(SEEDS, trial, CONTROLS)


if __name__ == "__main__":
    print(cw.ss.display(report()))
