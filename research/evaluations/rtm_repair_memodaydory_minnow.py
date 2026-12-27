"""MINNOW. Two norm reads around the same update and an ordinary query."""

import json

import rtm_repair_memodaydory_anchovy as a
import torch

s, y, o = a.s, a.y, a.o
COEFF = (17, 2, 8, 2)


def audit(masters):
    plans = [
        dict(zip(("net", "past", "trial", "prefix"), range(m, m + 4), strict=True))
        for m in masters
    ]
    vs = [v for p in plans for v in p.values()]
    if len(vs) != len(set(vs)) or not all(2109001 <= k < 2110000 for k in vs):
        raise ValueError("range or duplicate")
    return plans


def coordinates(r):
    rows = torch.arange(len(r))[:, None]
    heads = torch.arange(3)[None]
    columns = torch.cat((torch.zeros_like(r[:, :1]), (r[:, :2] > 0).long()), 1)
    return rows, heads, columns


def backup(cache, r):
    i, j, k = coordinates(r)
    return cache.state[i, j, :, k].clone(), k.clone()


def restore(cache, saved):
    original, k = saved
    i = torch.arange(len(k))[:, None]
    j = torch.arange(3)[None]
    mat = cache.state.clone()
    mat[i, j, :, k] = original
    return cache._replace(state=mat)


def gap(rec, rule, first, z):
    route = o.token(first, z) - 12
    h = 1 + rule.source[route]
    cols = rec.next.caches[0].state[torch.arange(len(z)), h].norm(dim=1)
    return cols[:, 1] - cols[:, 0]


def choose(stack, rule, early, env, mode):
    first = o.b.classify(early.logit[:, 0, 0]) * rule.first
    z = env.ask(first)
    if mode == "before":
        b = a.read(early.next, rule, first, z)
    second = a.consume(stack, early.next, first, z)
    if mode == "after":
        b = a.read(second.next, rule, first, z)
    if mode == "projected":
        route = o.token(first, z) - 12
        cols = second.logit[torch.arange(len(z)), 1 + rule.source[route]]
        b = o.b.classify(cols[:, 1].abs() - cols[:, 0].abs()) * rule.polarity[route]
    return o.Observation(first, z, b, env.finish(first, b)), second


@torch.no_grad()
def run(plan, wire):
    stack = o.t.make(plan["net"])
    rule = s.estimate(y.history(plan["past"], 4096, wire, COEFF))
    r, env = y.draw(plan["trial"], 512, wire, COEFF)
    prefix = 24 + torch.randint(4, (len(r),), generator=y.n.rng(plan["prefix"]))
    lo, *upper = o.setup(stack, o.Inputs(prefix, None))
    x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(len(r))]
    step = o.project(stack.nets[0], lo, x)
    saved = backup(step.cache, r)
    early = s.advance(stack, upper, x, step, a.write(step, r), False)
    paths = {}
    second = {}
    for mode in ("before", "after", "projected"):
        paths[mode], second[mode] = choose(stack, rule, early, env, mode)
    paths["external"] = s.direct(rule, r, env)
    base = paths["before"]
    if any(
        not torch.equal(v.z, base.z) or not torch.equal(v.a, base.a)
        for v in paths.values()
    ):
        raise ValueError("different initial action")
    left = gap(early, rule, base.a, base.z)
    right = gap(second["after"], rule, base.a, base.z)
    # Restore at the original checkpoint. Vectors alone do not undo downstream
    # writes; restart upper layers from the retained pre-decision boundary.
    restored = restore(early.next.caches[0], saved)
    if not torch.equal(restored.state, step.cache.state):
        raise ArithmeticError("lost a cell")
    clean = s.advance(stack, upper, x, step, None, False)
    cold = s.advance(stack, upper, x, step._replace(cache=restored), None, False)
    refs = [a.consume(stack, v.next, base.a, base.z) for v in (clean, cold)]
    return {
        "seeds": plan,
        "wire": wire,
        "metrics": {k: s.grade(v, base) for k, v in paths.items()},
        "diagnostics": {
            "before_min": float(left.abs().min()),
            "after_min": float(right.abs().min()),
            "crossed": int((o.b.classify(left) != o.b.classify(right)).sum()),
            "rollback_max": a.u.error((clean, refs[0]), (cold, refs[1])),
            "backup_values": saved[0].numel(),
            "upper_prefix_values": sum(v.numel() for c in upper for v in c),
        },
    }


def summary(rows):
    scores = {k: a.merge([r["metrics"][k] for r in rows]) for k in rows[0]["metrics"]}
    stats = {
        key: (min if key.endswith("_min") else max if key.endswith("_max") else sum)(
            row["diagnostics"][key] for row in rows
        )
        for key in rows[0]["diagnostics"]
    }
    return {
        "metrics": scores,
        "diagnostics": stats,
        "timing_loss": scores["before"]["hits"] > scores["after"]["hits"],
    }


if __name__ == "__main__":
    plans = iter(audit([2109001 + 100 * j for j in range(8)]))
    o.t.setup()
    data = {}
    for name, wires in y.families().items():
        rows = [run(next(plans), wires[i]) for i in (0, 2, 5, 7)]
        data[name] = {"rows": rows, "summary": summary(rows)}
    print(
        json.dumps(
            {
                "groups": data,
                "note": "grade fixed and lost favor the named row over before. Backup costs nine doubles plus two variable column indices per event and access to the upper boundary. Upper computations are replayed.",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
