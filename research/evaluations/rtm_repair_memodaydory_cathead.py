"""CATHEAD. Bind in embedding space, retain a skip read and cross one layer.

Intervention and direct controls share inputs, selectors and histories.
Independent decoding uses one mode's evidence only. Exact expansion still
counts in the strict comparison, so equality there rules out promotion.
"""

import json
from collections import Counter

import rtm_repair_memodaydory_bowsprit as b
import rtm_repair_memodaydory_outrigger as o
import rtm_repair_memodaydory_outrigger_gate as g
import torch
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(1485101, 1485109)


def cubic(x, roles):
    """[1, mean, role * marker diff x value diff] x [1, edit]."""
    if roles.shape != (len(x), 2) or not ((roles == 0) | (roles == 1)).all():
        raise ValueError("Two binary role indices per row required")
    mean = (x[:, 2] + x[:, 4]) / 2
    diff = (x[:, 2] - x[:, 4]) / 2
    marker = x[:, 1] - x[:, 3]
    cross = (marker[:, :, None] * diff[:, None, :]).flatten(1)
    # Swapping both slots must preserve the sign bit of zero as well.
    cross = cross.masked_fill(cross == 0, 0.0)
    ones = x.new_ones(len(x), 1)
    common = torch.cat((ones, mean), 1)[:, None].expand(-1, 2, -1)
    contrast = (1 - 2 * roles[:, :, None]) * cross[:, None, :]
    joint = torch.cat((common, contrast), 2)
    edit = torch.cat((ones, x[:, 6]), 1)
    return unit((joint[:, :, :, None] * edit[:, None, None, :]).flatten(2))


def join(left, right):
    return unit(torch.cat((left, right), 2))


def mix(net, slots):
    h = net.layer(slots.flatten(0, 1), 0).reshape_as(slots)
    return h, join(o.crossed(slots), o.crossed(h))


def alone(net, x, q, events, tools, head):
    """events contains no other mode. Do not call the two-query selector."""
    role = torch.tensor([b.infer(e) for e in events])[tools]
    gate = q[:, None] * (1 - 2 * role[:, None])
    slots = x.clone()
    slots[:, -1] = (x[:, 2] + x[:, 4]) / 2 + gate * ((x[:, 2] - x[:, 4]) / 2)
    _, design = mix(net, slots[:, None])
    return design[:, 0] @ head


def equal_scores(left, right):
    gap = float((left - right).abs().max())
    if not (
        torch.isfinite(left).all()
        and torch.isfinite(right).all()
        and gap <= b.TOL
        and torch.equal(left > 0, right > 0)
    ):
        raise ArithmeticError("Mode or implementation dependence")
    return gap


def evaluate(net, x, q, v, head):
    def run(events):
        slots = o.write(x, q, b.roles(events, v.tools))
        hidden, design = mix(net, slots)
        return slots, hidden, design @ head

    base = run(v.events)
    revised = run(b.revise(v.events))
    back = run(v.events)
    redo = run(b.revise(v.events))
    mask = (v.tools[:, None] == 0) & (torch.arange(2) == 0)
    for a, c, u, r in zip(base, revised, back, redo, strict=True):
        if not (
            b.identical(a[~mask], c[~mask]) and b.identical(a, u) and b.identical(c, r)
        ):
            raise ArithmeticError("State leaked or did not restore")
        if a.ndim == 4 and not b.identical(a[:, :, :-1], c[:, :, :-1]):
            raise ArithmeticError("Late change altered causal prefix")
    solo = torch.stack(
        [
            alone(net, x, q, tuple(e[i] for e in v.events), v.tools, head)
            for i in range(2)
        ],
        1,
    )
    gap = equal_scores(base[2], solo)
    changes = {
        k: int((a[mask] != c[mask]).reshape(int(mask.sum()), -1).any(1).sum())
        for k, a, c in zip(("writes", "states", "scores"), base, revised, strict=True)
    }
    return base[2], revised[2], mask, gap, changes


def count_edits(y, original, revised, mask):
    # On affected requests, switching the source swaps the forced responses.
    before = original > 0
    after = revised > 0
    truth = (y > 0).flip(1)
    need = truth != (y > 0)
    moved = before != after
    return {
        "rows": int(mask.sum()),
        "required": int((mask & need).sum()),
        "movedRequired": int((mask & need & moved).sum()),
        "unwanted": int((mask & ~need & moved).sum()),
        "fixed": int((mask & (before != truth) & (after == truth)).sum()),
        "lost": int((mask & (before == truth) & (after != truth)).sum()),
    }


def trial(seed):
    cfg, w, _ = fixture(seed)
    net = Dory(cfg, w, recurrent)
    triangle = Dory(cfg, w, parallel)
    t, v = b.scene(seed, 0), b.scene(seed, 1)
    roles = torch.cat((b.roles(t.events, t.tools), b.roles(v.events, v.tools)))
    target = t.forced.gather(1, t.role)
    n = len(t.x)
    x = torch.cat((t.x, v.x))
    h0 = net.layer(x, 0)
    h2 = net.layer(net.layer(h0, 1), 2)
    h4 = net.layer(net.layer(h2, 3), 4)
    scores = {}

    def read(design):
        return o.read(design[:n], design[n:], target)

    selectors = {}
    for level, h in zip(b.LEVELS, (x, h0, h2, h4), strict=True):
        q, s, hard = g.fit(h, t.forced, t.tools)
        selectors[level] = q
        scores[level + "_direct"] = s[n:].gather(1, roles[n:])
        scores[level + "_binary"] = hard[n:].gather(1, roles[n:])
        scores[level + "_ridge"] = read(o.before(h, q, roles))
        scores[level + "_hardRidge"] = read(o.before(h, o.hard(q), roles))
        scores[level + "_cubic"] = read(cubic(h, roles))

    q = selectors["embedding"]
    slots = o.write(x, q, roles)
    pre = o.before(x, q, roles)
    if not b.identical(o.crossed(slots), pre):
        raise ArithmeticError("Non-equivalent direct read")
    h, design = mix(net, slots)
    head = b.train_read(design[:n], target)
    scores["internal"] = design[n:] @ head
    scores["onlyLayer"] = read(o.crossed(h))
    scores["triangle"] = mix(triangle, slots[n:])[1] @ head
    gap = equal_scores(scores["internal"], scores["triangle"])
    raw = x[:, None].expand(-1, 2, -1, -1)
    clean = h0[:, None].expand(-1, 2, -1, -1)
    scores["output"] = read(join(pre, o.crossed(clean)))
    scores["outputSelected"] = read(join(pre, o.before(h0, selectors["l0"], roles)))
    for key, z in (
        ("removed", raw),
        ("mean", o.write(x, q * 0, roles)),
        ("opposite", o.write(x, q, 1 - roles)),
        ("hard", o.write(x, o.hard(q), roles)),
    ):
        _, alt = mix(net, z)
        scores[key + "_fixed"] = alt[n:] @ head
        scores[key + "_refit"] = read(alt)

    # All predictor fitting ends before revealing validation targets.
    base, changed, mask, isolated, changes = evaluate(net, v.x, q[n:], v, head)
    batch_gap = equal_scores(scores["internal"], base)
    y = v.forced.gather(1, v.role)
    if any(not z.isfinite().all() or z.shape != y.shape for z in scores.values()):
        raise ArithmeticError("Invalid validation score")
    edits = {**changes, **count_edits(y, base, changed, mask)}
    measures = {k: b.metric(z > 0, y) for k, z in scores.items()}
    comps = {
        k: b.compare(scores["internal"] > 0, z > 0, y, v.correction, v.order)
        for k, z in scores.items()
        if k != "internal"
    }
    wins = {
        k: all(measures["internal"][m] > measures[k][m] for m in b.METRICS)
        and c["minTool"] > 0
        and c["minSituation"] > 0
        for k, c in comps.items()
    }
    return {
        "measures": measures,
        "comparisons": comps,
        "wins": wins,
        "strictPass": all(wins.values()),
        "otherControlsPass": all(ok for k, ok in wins.items() if k != "triangle"),
        "edits": edits,
        "triangularError": gap,
        "isolatedError": isolated,
        "batchError": batch_gap,
    }


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = {str(seed): trial(seed) for seed in SEEDS}
    measures = {}
    wins = Counter()
    edits = Counter()
    for item in rows.values():
        for k, m in item["measures"].items():
            measures.setdefault(k, Counter()).update(m)
        wins.update(item["wins"])
        edits.update(item["edits"])
    return {
        "seeds": rows,
        "measures": measures,
        "wins": wins,
        "edits": edits,
        "strictPass": all(r["strictPass"] for r in rows.values()),
        "otherControlsPass": all(r["otherControlsPass"] for r in rows.values()),
        "maxErrors": {
            name: max(r[name] for r in rows.values())
            for name in ("triangularError", "isolatedError", "batchError")
        },
        "restoration": True,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
