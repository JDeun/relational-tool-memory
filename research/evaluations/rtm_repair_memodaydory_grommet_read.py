"""GROMMET. Paired interventions differing only in the relation sign."""

from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_cranse_cache as cache
import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_jackstay as j
import rtm_repair_memodaydory_jackstay_law as law
import torch
from rtm_repair_memodaydory_leeboard import transport


class Prefix(NamedTuple):
    clean: torch.Tensor
    state: cache.Cache


class Pair(NamedTuple):
    table: torch.Tensor
    mass: torch.Tensor
    xp: torch.Tensor
    xm: torch.Tensor
    hp: torch.Tensor
    hm: torch.Tensor


def prepare(net, scene):
    clean = net.layer(scene.x, 0)[:, None, -1].expand(-1, 2, -1)
    state = cache.prepare(net, scene.x[:, :-1])
    return Prefix(clean, cache.Cache(*(z.repeat_interleave(2, 0) for z in state)))


def write(net, prefix, mass, table):
    xp, xm = (cw.memory(mass, t) for t in (table, -table))

    def last(x):
        return cache.finish(net, prefix.state, x.flatten(0, 1)).reshape_as(x)

    return Pair(table, mass[:, None].expand_as(table), xp, xm, last(xp), last(xm))


def join(*args):
    return torch.cat(args, dim=-1)


def bias(x):
    return join(torch.ones_like(x[:, :, :1]), x)


def difference(pair):
    return (pair.xp - pair.xm) / 2, (pair.hp - pair.hm) / 2


def features(pair, clean):
    dx, dh = difference(pair)
    if not torch.equal(dx[:, :, :4], torch.zeros_like(dx[:, :, :4])) or not torch.equal(
        dx[:, :, 4:], pair.xp[:, :, 4:]
    ):
        raise ArithmeticError("Raw signed component mismatch")
    x, h = pair.xp, pair.hp
    outer = (x.unsqueeze(-1) * x.unsqueeze(-2)).flatten(-2)
    return {
        "internal": join(dx, dh),
        "raw": x,
        "post": h,
        "both": join(x, h),
        "rawDiff": dx,
        "postDiff": dh,
        "residual": join(dx, dh - dx),
        "direct2": join(x, outer),
        "output": clean + x,
        "clean": clean,
    }


def cut(z, where):
    return law.Estimate(*(v[where] for v in z))


def heads(net, train, prefix, estimates):
    designs, labels = [], []
    for k, t in train.items():
        events = cw.evidence(t)
        probabilities = transport(cut(estimates[k], slice(len(t.x))))
        for history in (events.original, events.measured):
            table = cw.infer(history)[t.tools]
            pair = write(net, prefix[k], probabilities.joint, table)
            designs.append(features(pair, prefix[k].clean))
            labels.append(cw.target(t.forced, table))
    target = torch.cat(labels)
    return {
        k: cw.b.train_read(bias(torch.cat([d[k] for d in designs])), target)
        for k in designs[0]
    }


def reference(net, scene, pair, w):
    # Full recurrences for both signs, including every prefix position.
    pos, neg = (cw.layer(net, scene.x, z) for z in (pair.xp, pair.xm))
    if not cw.b.identical(pos[:, :, :-1], neg[:, :, :-1]):
        raise ArithmeticError("A final write changed its causal prefix")
    a, b = pos[:, :, -1], neg[:, :, -1]
    error = max(float((a - pair.hp).abs().max()), float((b - pair.hm).abs().max()))
    if not error <= 1e-9:
        raise ArithmeticError("Cache mismatch")
    dx = (pair.xp - pair.xm) / 2
    return bias(join(dx, (a - b) / 2)) @ w, error


def predict(net, v, prefix, estimate, table, w):
    probs = transport(estimate)
    pair = write(net, prefix, probs.joint, table)
    design = features(pair, prefix.clean)
    pred = {k: bias(x) @ w[k] for k, x in design.items()}
    pred["triangle"] = pred["internal"]
    pred["internal"], err = reference(net, v, pair, w["internal"])
    err = max(err, cw.c.equal_scores(pred["triangle"], pred["internal"]))
    pred["reversed"] = bias(-design["internal"]) @ w["internal"]
    pred["removed"] = bias(torch.zeros_like(design["internal"])) @ w["internal"]
    for name, mass in (
        ("joint", probs.joint),
        ("product", probs.product),
        ("bins", estimate.joint),
        ("binProduct", estimate.product),
        ("hardLogit", cw.probabilities(estimate.hard)),
    ):
        pred[name] = j.direct(mass, table)
    pred["binary"] = cw.target(estimate.hard, table)
    pred["softBinary"] = cw.target(estimate.soft, table)
    if not all(
        z.shape == table.shape[:2] and z.isfinite().all() for z in pred.values()
    ):
        raise ArithmeticError("Invalid score")
    return pair, pred, err


def replay(net, v, prefix, e, estimate, w, before, after):
    """Rebuild every slot and both interventions from changed evidence."""

    def run(history):
        table = cw.infer(history)[v.tools]
        pair = write(net, prefix, estimate.joint, table)
        value = bias(join(*difference(pair))) @ w
        return (*pair, value)

    snapshots = [z.clone() for z in prefix.state]
    start = (*before[0], before[1]["triangle"])
    end = (*after[0], after[1]["triangle"])
    touched = torch.zeros_like(start[-1], dtype=torch.long)
    changes = {}
    for tool, mode in product(range(8), range(2)):
        scope = (v.tools[:, None] == tool) & (torch.arange(2) == mode)
        if not scope.any():
            raise ArithmeticError("Empty scope")
        touched += scope
        updated = cw.replace(e, tool, mode)
        new, undo, again = run(updated), run(e.original), run(updated)
        active = (start[0] != new[0]).any(2)
        if torch.any(active & ~scope):
            raise ArithmeticError("History crossed tool/mode boundary")
        row = {"scope": int(scope.sum())}
        for key, a, z, r, d, f in zip(
            (*Pair._fields, "score"), start, new, undo, again, end, strict=True
        ):
            if not (
                cw.b.identical(a, r)
                and cw.b.identical(z, d)
                and cw.b.identical(a[~active], z[~active])
                and cw.b.identical(z[scope], f[scope])
            ):
                raise ArithmeticError("Invalid history replay")
            row[key] = int(
                (a[scope] != z[scope]).reshape(int(scope.sum()), -1).any(1).sum()
            )
        possible = int((((start[0] != new[0]) & (start[1] > 0)).any(2)).sum())
        row["zeroMass"] = row["table"] - possible
        if row["mass"] or any(row[k] != possible for k in ("xp", "xm")):
            raise ArithmeticError("Unexpected probability or write change")
        row["answers"] = int(((new[-1] > 0) != (start[-1] > 0)).sum())
        changes[f"{tool}-{mode}"] = row
    if not torch.all(touched == 1) or not all(
        cw.b.identical(a, b) for a, b in zip(snapshots, prefix.state, strict=True)
    ):
        raise ArithmeticError("Prefix or coverage mismatch")
    return changes


def run(net, v, prefix, estimate, read):
    e = cw.evidence(v)
    start, end = (
        predict(net, v, prefix, estimate, cw.infer(history)[v.tools], read)
        for history in (e.original, e.measured)
    )
    probs = transport(estimate)
    moves = replay(net, v, prefix, e, probs, read["internal"], start, end)
    return probs, e, start, end, moves
