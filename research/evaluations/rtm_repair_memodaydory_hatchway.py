"""HATCHWAY. Certify binary decisions before executing the contextual layer."""

import math
from types import SimpleNamespace

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_grommet_law as law
import rtm_repair_memodaydory_grommet_read as r
import rtm_repair_memodaydory_gunport_read as rd
import rtm_repair_memodaydory_sternpost as sp
import rtm_repair_memodaydory_trysail as ts
import torch

SEEDS = range(1525101, 1525105)


def bound(net, w):
    path = "model.layers.0.mixer."
    c = (w[40:48] @ net.w[path + "out_proj.weight"]) * net.w[path + "norm.weight"]
    groups = c.reshape(net.c["linear_num_key_heads"], -1)
    return math.sqrt(groups.size(1)) * torch.linalg.vector_norm(groups, dim=1).sum()


def masks(s, z, a, w, b):
    mid = ts.mix(s, w[48] + z @ w[32:40], a)
    inactive = a == 0
    accept = inactive | (mid.abs() > a * b + 1e-9)
    return mid, inactive, accept


def endpoint(net, v, mass, table, w, gates):
    s = rd.j.direct(mass, table)
    a = gates[ts.group(s, table)]
    z = sp.slot(cw.memory(mass, table), w)
    b = bound(net, w)
    mid, idle, accept = masks(s, z, a, w, b)
    # Only necessary mode rows enter recurrence. No hidden state for accepted rows.
    i, j = (~accept).nonzero(as_tuple=True)
    result = mid.clone()
    if i.numel():
        slots = z[i, j]
        seq = torch.cat((v.x[i, :-1], slots[:, None]), dim=1)
        h = net.layer(seq, 0)[:, -1]
        result[i, j] = ts.mix(s[i, j], sp.value(slots, h - slots, w), a[i, j])
    # Full independent reference after fixing the reduced decisions.
    h = cw.layer(net, v.x, z)[:, :, -1]
    ref = ts.mix(s, sp.value(z, h - z, w), a)
    if not (
        torch.isfinite(ref).all()
        and torch.isfinite(result).all()
        and torch.equal(ref > 0, result > 0)
    ):
        raise ArithmeticError("Changed decision")
    error = float(((ref - result).abs() * (~accept)).max())
    excess = float(((ref - mid).abs() - a * b).clamp_min(0).max())
    if max(error, excess) > 1e-9:
        raise ArithmeticError("Uncertified score")
    counts = {
        "rows": s.numel(),
        "idle": int(idle.sum()),
        "skipped": int(accept.sum()),
        "idleBoth": int(idle.all(1).sum()),
        "skippedBoth": int(accept.all(1).sum()),
        "extraDisagree": int((accept & ~idle & ((result > 0) != (s > 0))).sum()),
        "active": int(i.numel()),
        "mismatches": int(((ref > 0) != (result > 0)).sum()),
    }
    return counts, max(error, excess)


def trial(seed):
    cfg, w, _ = cw.fixture(seed)
    net = cw.Dory(cfg, w, cw.recurrent)
    train = law.scene(seed, 0, ordinary=True)
    v0 = next(iter(train.values()))
    empty = r.prepare(net, SimpleNamespace(x=torch.zeros_like(v0.x)))
    estimates, theta, table = ts.train_maps(train, law.evidence(seed, 0))
    batches, y = rd.training(net, train, estimates, empty)
    prefixes = []
    for v in train.values():
        prefixes.extend([r.prepare(net, v)] * 2)
    if not all(
        torch.equal(b.clean, p.clean) for b, p in zip(batches, prefixes, strict=True)
    ):
        raise ArithmeticError("Mismatched training inputs")
    weights, _ = sp.heads(net, prefixes, batches, y)
    other = seed + 10000000
    aux = law.scene(other, 0, ordinary=True)
    est = ts.held(aux, law.evidence(other, 0), theta, table)
    gates = ts.calibration(net, aux, empty, est, weights)
    # Generate held-out requests only after the adapter and gates are frozen.
    valid = law.scene(seed, 1, ordinary=True)
    est = ts.held(valid, law.evidence(seed, 1), theta, table)

    w = weights[1]["internal"]
    alpha = gates["internal"][1]
    cells = {}
    error = 0.0
    for p, v in valid.items():
        e = cw.evidence(v)
        mass = r.transport(est[p]).joint
        for tag, history in (("before", e.original), ("after", e.measured)):
            c, delta = endpoint(net, v, mass, cw.infer(history)[v.tools], w, alpha)
            cells[p + "/" + tag] = c
            error = max(error, delta)
    return {"cells": cells, "bound": float(bound(net, w)), "maxError": error}


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = {str(s): trial(s) for s in SEEDS}
    totals = {}
    for run in rows.values():
        cw.ss.add_counts(totals, run["cells"])
    return {
        "cells": totals,
        "seeds": rows,
        "maxError": max(t["maxError"] for t in rows.values()),
        "extraEverywhere": all(
            t["idle"] < t["skipped"] and t["idleBoth"] < t["skippedBoth"]
            for t in totals.values()
        ),
    }


if __name__ == "__main__":
    print(cw.ss.display(report()))
