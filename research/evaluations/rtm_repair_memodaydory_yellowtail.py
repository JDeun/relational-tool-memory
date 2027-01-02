"""YELLOWTAIL. Recurrent evidence columns, followed by a transient native read."""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_amberjack as a
import rtm_repair_memodaydory_orca as o
import torch
from torch.nn import functional as F

D = o.DT
U = a.UNIT
ONE = U**3
THRESHOLD = 1e-11


def same(x, y):
    return torch.equal(
        x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
    )


def audit(base):
    env = a.wiring(base)
    for row in env:
        row["net"] = row["cal"] + 5
    flat = [v for r in env for v in r.values()]
    if len(flat) != len(set(flat)) or not all(base <= k < base + 1000 for k in flat):
        raise ValueError("conflict")
    return env


def advance(z, prob):
    """One delta rule per axis, one head per polarity. No value injection."""
    n = len(z)
    if (
        z.shape != (n, 2, 3, 1)
        or prob.shape != (n, 6)
        or not ((prob >= 0) & (prob <= 1)).all()
    ):
        raise ValueError("mass or multiplier")
    k = torch.eye(3, dtype=D)[None, :, None, :].expand(n, -1, 2, -1)
    beta = 1 - prob.reshape(n, 2, 3).transpose(1, 2)
    return o.g.s.advance(
        z, torch.zeros(n, 2, dtype=D), beta, k, torch.zeros(n, 3, 2, 1, dtype=D)
    )


def scan(factors):
    z = torch.ones(len(factors), 2, 3, 1, dtype=D)
    check = torch.ones(len(factors), 6, dtype=D)
    for row in factors.unbind(1):
        z = advance(z, row)
        check = check * row
        if not same(z.flatten(1), check):
            raise ArithmeticError("native product")
    return z


def prior(stats):
    return stats.prod.to(D) / U


def revised(log, stats, fit, reply):
    """Link and repeat are dependent on one old pair. Do not multiply their marginal."""
    arm, first, code = reply
    r, _, _, m = fit
    n = len(arm)
    rows = torch.arange(n)
    out = torch.ones(n, 4, 6, dtype=D)
    out[:, :3] = prior(stats)
    j = torch.where(arm == 4, 2, (arm - 1).clamp(0, 2))
    t = a.types(log.x[:, 2].long())
    like = a.chance((t < 0) == (code[:, None, None] == 1), r)
    check = a.chance(code[:, None] == torch.arange(2), m)
    multiplier = torch.where((arm == 4)[:, None, None], like, check[..., None])
    changed = (stats.pair[rows, j] * multiplier).sum(1).to(D) / (16 * U)
    active = (arm > 0) & (arm <= 4)
    out[rows[active], j[active]] = changed[active]
    use = arm >= 5
    likelihood = a.probe(fit)[arm[use] - 5, (first[use] < 0).long(), code[use]]
    out[use, 3] = likelihood.to(D) / U
    return out


def split(z, early, first, later):
    mass = torch.where(early == first[:, None], z[:, 0, :, 0], z[:, 1, :, 0])
    return mass / mass.sum(-1, keepdim=True), early * later * first[:, None]


class Read(NamedTuple):
    step: object
    h: torch.Tensor
    v: torch.Tensor
    net: object


def prepare(stack, early, later):
    n = len(early)
    lo, mid, hi = (o.t.expand(x, n) for x in stack.prev)
    for word in (early, later):
        x = F.pad(word.to(D), (0, 5))
        lo, h = o.b.native(stack.nets[0], 0, lo, x)
        mid, h = o.b.native(stack.nets[1], 2, mid, h)

        net = stack.nets[2]
        step = o.project(net, hi, h)
        hi = step.cache
    key = o.g.cache._MIX
    mat = net.w[key + "out_proj.weight"] * net.w[key + "norm.weight"][None]
    v = torch.linalg.solve(mat.T, torch.eye(8, dtype=D)[:, 0])
    return Read(step, h, v, net), (lo, mid, hi)


def reference(stack, early, later):
    saved = [o.t.expand(x, len(early)) for x in stack.prev]
    for word in (early, later):
        x = F.pad(word.to(D), (0, 5))
        for i, net in enumerate(stack.nets):
            saved[i], x = o.b.native(net, 2 * i, saved[i], x)
    return saved


def decode(read, col, direction, mode="write"):
    step, h, v, net = read
    if mode == "plain":
        raw = o.b.raw(step, step.cache)
    else:
        q = step.q.clone()
        q[:, 0] = direction * torch.sign(step.gate[:, :1]) / math.sqrt(3)
        # Only the first value head borrows the special query.
        special = step._replace(q=q)
        z = step.cache.state.clone()
        z[:, 0, :, 0] = col
        raw = o.b.raw(special, step.cache._replace(state=z))
    hidden = o.g.post(net, 4, h, step.gate, raw, Counter())
    return (hidden - h) @ v


def label(s, tol=THRESHOLD):
    if not torch.isfinite(s).all():
        raise ValueError("unstable")
    return torch.where(s >= -tol, 1, -1)


def play(read, z, early, first, later):
    col, direction = split(z, early, first, later)
    result = decode(read, col, direction)
    return z, col, result, label(result)


def policy(stats, fit, x, z):
    stored = (z.flatten(1) * ONE).long()
    if not torch.equal(stored, stats.base):
        raise ArithmeticError("prior")
    possible = a.expand(stats._replace(base=stored), fit)
    return a.best(a.plan(possible, x)[0], "active")


def run(seeds, rates, n):
    fit = a.calibrate(seeds["cal"], a.BASIC)
    dev = a.Device(rates, seeds, n)
    early = dev.first
    stats = a.evidence(dev.ledger, fit)
    z0 = scan(prior(stats))
    arm, first = policy(stats, fit, early, z0)
    direct = a.expand(stats, fit)
    other = a.best(a.plan(direct, early)[0], "active")
    if not all(same(x, y) for x, y in zip((arm, first), other, strict=True)):
        raise ArithmeticError("different action")
    reply = dev.respond(arm, first)
    z1 = scan(revised(dev.ledger, stats, fit, reply))
    target = a.after(direct, reply)
    if not torch.equal(z1.flatten(1) * (U * ONE), target):
        raise ArithmeticError("updated weights")
    later = dev.later()
    stack = o.t.make(seeds["net"])
    read, normal = prepare(stack, early, later)
    old = play(read, z0, early, first, later)
    new = play(read, z1, early, first, later)
    for proof, factors in (
        (old, prior(stats)),
        (new, revised(dev.ledger, stats, fit, reply)),
    ):
        played = play(read, scan(factors), early, first, later)
        if not all(same(x, y) for x, y in zip(proof, played, strict=True)):
            raise ArithmeticError("rollback")
    _, col, score, decision = new
    _, direction = split(z1, early, first, later)
    compare = {
        "native": decision,
        "exact": a.answer(target, early, first, later),
        "raw": label((col * direction).sum(-1)),
        "strict": label(score, 0),
        "withdraw": old[-1],
        "plain": label(decode(read, col, direction, "plain")),
        "erase": label(decode(read, col * 0, direction)),
        "invert": label(decode(read, -col, direction)),
    }

    for left, right in zip(normal, reference(stack, early, later), strict=True):
        if not all(same(u, v) for u, v in zip(left, right, strict=True)):
            raise ArithmeticError("contaminated cache")
    truth = dev.answers()
    ref = torch.stack([first, decision], 1) == truth
    match = a.types(early) == first[:, None]
    tie = (target * match * a.types(later)).sum(1) == 0
    metrics = {}
    for name, y in compare.items():
        hit = torch.stack([first, y], 1) == truth
        metrics[name] = {
            **a.metrics(hit, ref, arm),
            "different": int((decision != y).sum()),
        }

    def count(mask):
        return torch.bincount(arm[mask], minlength=8).tolist()

    change = old[-1] != decision
    return {
        "seeds": seeds,
        "fit": fit,
        "arms": metrics,
        "by_action": {
            "used": count(arm >= 0),
            "changed_mass": count((old[0] != new[0]).flatten(1).any(-1)),
            "changed_column": count((old[1] != new[1]).any(-1)),
            "corrected": count(change & ref[:, 1]),
            "lost": count(change & ~ref[:, 1]),
            "pair_fixed": count(change & ref.all(1)),
            "pair_lost": count(change & ref[:, 0] & ~ref[:, 1]),
        },
        "ties": int(tie.sum()),
        "classified_tie": int((score.abs() <= THRESHOLD).sum()),
        "tie_disagree": int(((score.abs() <= THRESHOLD) != tie).sum()),
        "protected": n,
        "restored": n,
        "ledger_bytes": sum(t.numel() * t.element_size() for t in dev.ledger) // n,
        "state_bytes": z1.numel() * z1.element_size() // n,
        "column_bytes": col.numel() * col.element_size() // n,
        "vector_norm": float(read.v.norm()),
    }


def group(rows):
    summary = a.summarize(rows, "native")
    by = {
        k: torch.tensor([e["by_action"][k] for e in rows]).sum(0).tolist()
        for k in rows[0]["by_action"]
    }
    totals = {
        k: sum(r[k] for r in rows)
        for k in ("protected", "restored", "ties", "classified_tie", "tie_disagree")
    }
    passed = all(
        min(summary[k]["pair_gap"], summary[k]["pair_loo"]) > 0
        for k in ("raw", "exact")
    )
    return {
        "rows": rows,
        "summary": summary,
        "by_action": by,
        "totals": totals,
        "passed": passed,
    }


if __name__ == "__main__":
    plan = audit(2404001)
    o.t.setup()
    result = {
        k: group([run(seed, rates, 256) for seed in plan[i : i + 16]])
        for k, rates, i in (("same", a.BASIC, 0), ("shift", a.SHIFT, 16))
    }
    result["actions"] = a.ACTIONS
    result["note"] = (
        "Two extra 3x1 heads for likelihood scans. The second answer borrows a value column of layer 4 and a private query. The FP64 toy backbone is random. Exact first choices are checked. Positive gaps and fixes favor native over each comparator. All share the observed reply, including ablations that ignore it for their second answer. Byte counts are logical payload per tool, excluding temporary storage, the action transcript, calibration and the 8-element extraction vector."
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))
