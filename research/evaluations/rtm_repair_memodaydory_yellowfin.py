"""YELLOWFIN. Gate sign compensation and rematching the source of old receipts."""

import json
from collections import Counter

import rtm_repair_memodaydory_moonfish as m
import rtm_repair_memodaydory_swordfish as sw
import torch
from torch.nn import functional as F

g, o, a, DT = m.g, m.o, m.a, m.DT
BASE = tuple(2308001 + 100 * j for j in range(4))
PHASES = ("mislinked", "correct", "undo", "redo")


def audit(bases):
    rows = []
    flat = []
    for b in bases:
        flat.extend([b, b + 1])
        env = []
        for k in range(10):
            i = b + 4 + 4 * k
            row = {"wire": i, "past": i + 1, "test": i + 2}
            if k < 6:
                row["feedback"] = i + 3
            env.append(row)
            flat.extend(row.values())
        rows.append({"net": b, "init": b + 1, "environments": env})
    if len(set(flat)) != len(flat) or not all(2308001 <= s < 2309000 for s in flat):
        raise ValueError("invalid seed")
    return rows


def swapped(log):
    parts = []
    for t in log:
        u = t.clone()
        u[:2, :, 4] = t[:2, :, 4].flip(0)
        parts.append(u)
    return g.Ledger(*parts)


def total(log):
    return g.sufficient(log)[0].long()


def correction(log):
    z = log.observed()[:2].long()
    return (z[0, :, :4] - z[1, :, :4]) * (z[1, :, 4:] - z[0, :, 4:])


def infer(stat, current):
    corr = torch.tensor(27 / 64, dtype=DT)
    aligned = stat.to(DT) @ g.ROLES.T
    active = g.ROLES.abs().sum(1)
    loglik = (
        (12 * active + aligned) * torch.log1p(corr)
        + (12 * active - aligned) * torch.log1p(-corr)
    ) / 2
    p = torch.softmax(loglik + g.PRIOR.log(), 1)
    z = current.observed()
    prior = ((p @ g.ROLES) * z[:, :, :4]).sum(2) * (9 / 16)
    v = z[:, :, 4] / 4
    return (prior + v) / (1 + prior * v), p.argmax(1)


def data(seeds, n):
    roles = g.wire(seeds["wire"])
    old = sw.draw(seeds["past"], 12, roles, True)
    current, x, b = sw.draw(seeds["test"], n, roles)
    q = F.normalize(x, dim=-1)
    y = g.signed((b[:, None] * q).sum(2))
    if "feedback" in seeds:
        rng = torch.Generator().manual_seed(seeds["feedback"])
        act = 2 * torch.randint(2, y.shape, generator=rng) - 1
        reward = (
            act * y * torch.where(torch.randint(8, y.shape, generator=rng) == 0, -1, 1)
        )
        return a.Example(infer(total(old), current)[0], q, act * reward)
    return swapped(old), current, q, y


def combine(env, n):
    if not all("feedback" in s for s in env):
        raise ValueError("training only")
    return a.Example(
        *(torch.cat(z) for z in zip(*(data(s, n) for s in env), strict=True))
    )


def read_vector(stack):
    net = stack.nets[2]
    key = o.g.cache._MIX
    mat = net.w[key + "out_proj.weight"] * net.w[key + "norm.weight"][None, :]
    target = torch.zeros(8, dtype=DT)
    target[0] = 1
    v = torch.linalg.solve(mat.T, target)
    return v, {
        "condition": float(torch.linalg.cond(mat)),
        "norm": float(v.norm()),
        "error": float((mat.T @ v - target).abs().max()),
    }


def branch(stack, readout, theta, mu, questions, mode):
    lo, mid, hi = (o.t.expand(c, len(mu)) for c in stack.prev)
    relation = m.column(theta, "two", mu)
    scores = []
    taps = []
    states = []
    for q in questions.unbind(1):
        lo, mid, h = a.lower(stack, lo, mid, q)
        step = o.project(stack.nets[2], hi, h)
        hi = step.cache
        raw = o.b.raw(step, hi)

        def emit(u, n=stack.nets[2], slot=h, gate=step.gate):
            return o.g.post(n, 4, slot, gate, u, Counter())

        score = (relation * m.query(q)).sum(1)
        taps.append(score)
        if mode != "unadjusted":
            score = score * torch.sign(step.gate[:, 0])
        if mode == "invert":
            score = -score
        if mode == "erase":
            changed = raw
        else:
            desired = raw[:, 0, 0] + score
            if mode == "direct":
                changed = m.raw_slot(raw, desired)
            else:
                changed = o.b.raw(step, m.patch(step, desired))
        scores.append((emit(changed) - emit(raw)) @ readout)
        states.append(m.State(lo, mid, hi, relation))
    return torch.stack(scores, 1), torch.stack(taps, 1), states


def equal(u, v):
    return torch.equal(
        u.contiguous().view(torch.uint8), v.contiguous().view(torch.uint8)
    )


def rematch(stack, v, theta, row, n):
    history, new, x, truth = data(row, n)
    stat = total(history)
    phases = {}
    for i, k in enumerate(PHASES):
        if i:
            stat = stat + correction(history)
            history = swapped(history)
        full = total(history)
        mu, mapping = infer(stat, new)
        check, other = infer(full, new)
        if not (equal(stat, full) and equal(mu, check) and equal(mapping, other)):
            raise ArithmeticError("matching")
        score, scalar, states = branch(stack, v, theta, mu, x, "native")
        repeated, _, baseline = branch(stack, v, theta, check, x, "native")
        relation = states[0].relation
        if not equal(score, repeated) or not equal(relation, baseline[0].relation):
            raise ArithmeticError("replay")
        verified = m.check(stack, a.Example(mu, x, truth), states)
        if verified != [n, n]:
            raise ArithmeticError("ordinary state")
        phases[k] = (score, relation, mapping)
        if i == 1:
            table = {
                "chosen": score,
                "scalar": scalar,
                "cube": g.predict(mu, x),
                "linear": g.predict(mu, x, True),
            }
            for mode in ("direct", "invert", "erase", "unadjusted"):
                table[mode] = branch(stack, v, theta, mu, x, mode)[0]
    for before, after in (("mislinked", "undo"), ("correct", "redo")):
        if not all(
            equal(u, w) for u, w in zip(phases[before], phases[after], strict=True)
        ):
            raise ArithmeticError("undo")
    table["mislinked"] = phases["mislinked"][0]
    report = m.summarize(table, truth, slice(None))
    jump = int((phases["correct"][2] != phases["mislinked"][2]).sum())
    memory = int((phases["correct"][1] != phases["mislinked"][1]).any(1).sum())
    return {
        "arms": report,
        "changed_roles": jump,
        "changed_columns": memory,
        "replayed_per_phase": n,
        "old_bytes": sum(z.numel() * z.element_size() for z in history),
        "direct_max_abs": float((table["chosen"] - table["direct"]).abs().max()),
    }


def run(seeds):
    stack = o.t.make(seeds["net"])
    env = seeds["environments"]
    train, valid = combine(env[:4], 256), combine(env[4:6], 128)
    start = 0.05 * torch.randn(
        2, generator=torch.Generator().manual_seed(seeds["init"]), dtype=DT
    )
    theta, meta = m.train(
        stack, start, "output", train, valid, m.prep(stack, train), m.prep(stack, valid)
    )
    vector, diagnostics = read_vector(stack)
    rows = [rematch(stack, vector, theta, s, 128) for s in env[6:]]
    keys = rows[0]["arms"]
    summary = {
        k: {p: sum(r["arms"][k][p] for r in rows) for p in rows[0]["arms"][k]}
        for k in keys
    }
    return {
        "seeds": seeds,
        "fit": meta,
        "diagnostics": diagnostics,
        "network": summary,
        "environments": rows,
    }


def result(rows):
    items = [e for r in rows for e in r["environments"]]
    return {
        "rows": rows,
        "networks": g.summary([r["network"] for r in rows], "chosen"),
        "environments": g.summary([e["arms"] for e in items], "chosen"),
        "verified": sum(e["replayed_per_phase"] for e in items),
        "changed_roles": sum(e["changed_roles"] for e in items),
        "changed_columns": sum(e["changed_columns"] for e in items),
        "note": "Per phase. Four phases share the same test cases. Discordances favor compensated native reads after the external source correction. An environment retains old actions and rewards as int8 plus mapping, aggregate and auxiliary states. Read vector is model-specific. Scalar and cube avoid paired output calls.",
    }


if __name__ == "__main__":
    plan = audit(BASE)
    o.t.setup()
    print(json.dumps(result([run(s) for s in plan]), sort_keys=True, allow_nan=False))
