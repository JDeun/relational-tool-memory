"""GUNPORT. Context, duplication and ridge controls on identical writes."""

from itertools import product
from math import sqrt
from typing import NamedTuple

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_grommet_read as r
import rtm_repair_memodaydory_jackstay as j
import torch


class Inputs(NamedTuple):
    pair: r.Pair
    blank: torch.Tensor
    clean: torch.Tensor
    token: torch.Tensor


def inputs(net, v, prefix, empty, mass, table):
    pair = r.write(net, prefix, mass, table)
    blank = r.write(net, empty, mass, table)
    if not torch.equal(pair.xp, blank.xp):
        raise ArithmeticError("Blanking changed the write")
    token = v.x[:, None, -1].expand_as(pair.xp)
    return Inputs(pair, blank.hp, prefix.clean, token)


def combine(x, h):
    return r.join(x, h) / sqrt(2)


def features(batch):
    q = batch.pair
    x = q.xp
    data = r.features(q, batch.clean)
    data["signedOnly"] = data.pop("internal")
    data.update(
        internal=combine(x, q.hp),
        blank=combine(x, batch.blank),
        copy=r.join(x, x),
        normalizedCopy=combine(x, x),
        untouched=combine(batch.token, batch.clean),
    )
    return data


def training(net, t, estimates, empty):
    batches, labels = [], []
    for k, v in t.items():
        p = r.prepare(net, v)
        a = r.transport(r.cut(estimates[k], slice(len(v.x))))
        e = cw.evidence(v)
        for history in (e.original, e.measured):
            table = cw.infer(history)[v.tools]
            batches.append(inputs(net, v, p, empty, a.joint, table))
            labels.append(cw.target(v.forced, table))
    return batches, torch.cat(labels)


def fit(designs, y):
    w = {k: cw.b.train_read(r.bias(x), y) for k, x in designs.items()}
    d = r.bias(designs["raw"]).flatten(0, 1)
    p = torch.full((d.shape[1],), 0.05, dtype=d.dtype)
    p[0] = 0.1
    w["half"] = torch.linalg.solve(d.T @ d + torch.diag(p), d.T @ y.flatten())
    return w


def heads(batches, y):
    rows = [features(b) for b in batches]
    return fit({k: torch.cat([row[k] for row in rows]) for k in rows[0]}, y)


def read(pair, w):
    return r.bias(combine(pair.xp, pair.hp)) @ w["internal"]


def alternatives(pred, estimate, probs, table):
    for key, mass in (
        ("joint", probs.joint),
        ("product", probs.product),
        ("bins", estimate.joint),
        ("binProduct", estimate.product),
        ("hardLogit", cw.probabilities(probs.hard)),
    ):
        pred[key] = j.direct(mass, table)
    pred["binary"] = cw.target(probs.hard, table)
    pred["softBinary"] = cw.target(probs.soft, table)
    if not all(
        z.shape == table.shape[:2] and z.isfinite().all() for z in pred.values()
    ):
        raise ArithmeticError("Bad prediction")


def recurrent(net, v, q):
    a, b = (cw.layer(net, v.x, z) for z in (q.xp, q.xm))
    if not cw.b.identical(a[:, :, :-1], b[:, :, :-1]):
        raise ArithmeticError("Changed causal prefix")
    out = q._replace(hp=a[:, :, -1], hm=b[:, :, -1])
    error = max(float((out.hp - q.hp).abs().max()), float((out.hm - q.hm).abs().max()))
    if not error <= 1e-9:
        raise ArithmeticError("Bad triangular reference")
    return out, error


def predict(net, v, batch, probs, estimate, w):
    q = batch.pair
    data = features(batch)
    data["half"] = data["raw"]
    pred = {k: r.bias(x) @ w[k] for k, x in data.items()}
    pred["triangle"] = pred["internal"]
    rec, error = recurrent(net, v, q)
    pred["internal"] = read(rec, w)
    for k, l in (("raw", "normalizedCopy"), ("copy", "half"), ("internal", "triangle")):
        error = max(error, cw.c.equal_scores(pred[k], pred[l]))
    for k, z in (
        ("reversed", combine(q.xm, q.hm)),
        ("blankFixed", data["blank"]),
        ("noWrite", data["untouched"]),
        ("removed", torch.zeros_like(data["internal"])),
    ):
        pred[k] = r.bias(z) @ w["internal"]
    alternatives(pred, estimate, probs, q.table)
    return q, pred, error


def replay(net, v, prefix, e, probs, scorer, start, end):
    def rebuild(history):
        t = cw.infer(history)[v.tools]
        pair = r.write(net, prefix, probs.joint, t)
        return (*pair, scorer(pair))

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


def run(net, v, empty, estimate, w):
    e = cw.evidence(v)
    prefix = r.prepare(net, v)
    probs = r.transport(estimate)
    start, end = (
        predict(
            net,
            v,
            inputs(net, v, prefix, empty, probs.joint, cw.infer(h)[v.tools]),
            probs,
            estimate,
            w,
        )
        for h in (e.original, e.measured)
    )
    updates = replay(net, v, prefix, e, probs, lambda pair: read(pair, w), start, end)
    return probs, e, start, end, updates
