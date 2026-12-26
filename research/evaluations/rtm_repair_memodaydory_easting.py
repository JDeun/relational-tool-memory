"""EASTING. Independent fresh tool episodes and reversible history edits."""

import json
import sys

import rtm_repair_memodaydory_northing as n
import torch
from rtm_repair_memodaydory_caravel import FIELDS, record
from rtm_repair_memodaydory_carina import exchange, pairs
from rtm_repair_memodaydory_northing import b, c, g, y

STUDY = (
    "six",
    n.PRIMARY,
    "before.nonlinear",
    "before.remove",
    "before.reverse",
    "before.noFeedback",
    "always.matrix",
    "omitted",
    "known",
)


def evaluation(env, seed):
    gen = torch.Generator().manual_seed(seed * 100 + 61)
    sigma = torch.randint(3, (256,), generator=gen)
    grid = y.GRID[3 * env + sigma]
    log = y.log(grid, 8, gen)
    return log, grid, sigma


def snapshot(net, log, fit, kind, padded=False):
    freq = b.k.counts(log)
    z, sign, base = b.canonical(freq, fit["base"], True)
    model = fit["models"]["matrix"]
    theta = model["theta"]
    active, _ = n.gate(z, base, sign, model["gates"][kind], kind)
    take = active.nonzero().flatten()
    pred = base.clone()
    facts = {"active": active[:, None], "base": base * sign, "sign": sign}
    if len(take):
        batch = z[take]
        if padded:
            # A fixed nonempty histogram is needed for normalized features.
            batch = torch.zeros_like(z)
            batch[:, 0] = 8
            batch[take] = z[take]
        _, mem, cal, _ = b.inputs(net, batch)
        out = b.az.read(net, mem, cal, theta, "matrix")
        factors = b.az.s.factors(torch.cat((mem.x, cal), 1), theta, "matrix")
        delta = b.az.s.materialize(factors)
        direction = b.az.s.next_query(
            net, mem, b.az.s.position(net, out.route)
        ).direction
        for key, x in {
            "write": delta,
            "state": mem.previous.state + delta,
            "first": out.first,
            "direction": direction,
            "second": out.second,
        }.items():
            storage = x.new_zeros(len(log), x[0].numel())
            storage[take] = x.flatten(1)[take] if padded else x.flatten(1)
            facts[key] = storage
        residual = b.az.decode(out, theta).flatten(1) / 4
        pred[take] += residual[take] if padded else residual
    facts["result"] = pred * sign
    return facts


def changes(tensors, mask):
    a, d, undo, redo = tensors
    g.require(a.equal(undo) and d.equal(redo), "restoration failed")
    g.require(a[~mask].equal(d[~mask]), "collateral change")
    return (a != d).reshape(len(a), -1).any(1)


def audit(net, log, fit, kind, cases, primary):
    pick = pairs(log)
    valid = pick[0]
    levels = [log]
    for _ in range(3):
        levels.append(exchange(levels[-1], pick))
    g.require(log.equal(levels[2]) and levels[1].equal(levels[3]), "log edits")
    states = [snapshot(net, h, fit, kind) for h in levels]
    fixed = [snapshot(net, h, fit, kind, True) for h in levels]
    for x, padded in zip(states, fixed, strict=True):
        g.require(
            n.same(c.policy(x["result"], kind), c.policy(padded["result"], kind)),
            "pad policy",
        )
    before, after = [row["active"].flatten() for row in states[:2]]
    both = valid & before & after
    same_rows = valid[cases.index]
    result = {
        "eligible": int(valid.sum()),
        "both": int(both.sum()),
        "off": int((valid & before & ~after).sum()),
        "on": int((valid & ~before & after).sum()),
        "neither": int((valid & ~before & ~after).sum()),
    }
    for key in sorted(set().union(*(row.keys() for row in states))):
        default = next(row[key] for row in states if key in row)
        for prefix, items in (("packed", states), ("fixed", fixed)):
            old, new, undo, redo = [
                row.get(key, torch.zeros_like(default)) for row in items
            ]
            g.require(old.equal(undo) and new.equal(redo), "state restore")
            changed = (old != new).flatten(1).any(1)
            outside = changed & ~valid
            result[prefix + "_outside_" + key] = int(outside.sum())
            result[prefix + "_max_" + key] = (
                float((old[outside].double() - new[outside].double()).abs().max())
                if outside.any()
                else 0.0
            )
            if prefix == "packed":
                include = (
                    both
                    if key in ("write", "state", "first", "direction", "second")
                    else valid
                )
                result[key] = int((changed & include).sum())
    for method in ("base", "result"):
        traces = [c.trace(c.policy(row[method], kind), cases) for row in states]
        if method == "result":
            g.require(traces[0].equal(primary), "unexpected primary")
        for i, part in enumerate(("answer", "action")):
            change = changes([trace[:, i] for trace in traces], same_rows)
            result[method + "_" + part] = int(change.sum())
            result[method + "_" + part + "_both"] = int(
                (change & both[cases.index]).sum()
            )
    delta = []
    for state in states:
        x = c.trace(c.policy(state["result"], kind), cases)
        ref = c.trace(c.policy(state["base"], kind), cases)
        delta.append(x[:, 0] != ref[:, 0])
    result["changed_correction_status"] = int(changes(delta, same_rows).sum())
    return result


def report(raw):
    env = raw["env"]
    seed = raw["seed"]
    net = g.network(seed)
    fit = n.unpack(raw)
    log, grid, sigma = evaluation(env, seed)
    freq = b.k.counts(log)
    decisions = {kind: n.decide(net, freq, fit, kind, env)[0] for kind in c.KINDS}
    # No probe or target generated before every candidate plan is fixed.
    cases = c.targets(grid, seed + 10000)
    strata = 2 * sigma[cases.index] + cases.cell
    scores = {}
    edits = {}
    for kind, plans in decisions.items():
        primary = "common" if kind == "Z" else n.PRIMARY
        paths = {m: c.observe(v, cases, kind) for m, v in plans.items()}
        anchor = paths[primary]
        rows = {}
        for name, path in paths.items():
            # The row is the second argument. Its wins count cases the anchor missed.
            counts = record(anchor, path)
            totals = record(path, anchor).sum(0)
            totals[-4:] = counts.sum(0)[-4:]
            rows[name] = {"actual": totals.tolist()}
            if name in STUDY or name == "common":
                detail = record(path, anchor)
                detail[:, -4:] = counts[:, -4:]
                groups = detail.new_zeros(6, detail.size(1)).index_add_(
                    0, strata, detail
                )
                g.require(groups.sum(0).equal(totals), "strata")
                rows[name]["groups"] = groups.tolist()
        if kind != "Z":
            edits[kind] = audit(net, log, fit, kind, cases, anchor[0])
        scores[kind] = rows
    return {"env": env, "initial": raw["initial"], "edits": edits, "scores": scores}


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        models = json.load(fp)
    return {
        "seeds": {k: report(v) for k, v in models.items()},
        "fields": FIELDS,
        "groups": "2*(sigma+1)+polarity",
        "wins": "row only correct against before.matrix or common",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
