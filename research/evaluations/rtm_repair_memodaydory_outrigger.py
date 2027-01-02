"""OUTRIGGER. Learn how to bind markers to values before a final correction.

All paths know the layout of the synthetic fields. The true order, label,
edit class and whether a switch is needed are not inputs to prediction.
"""

import json
from collections import Counter

import rtm_repair_memodaydory_bowsprit as b
import rtm_repair_memodaydory_outrigger_gate as g
import torch
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(1483101, 1483109)


def write(x, gate, roles):
    selected = g.select(x, gate, roles)
    out = x[:, None].expand(-1, 2, -1, -1).clone()
    out[:, :, -1] = selected
    return out


def design(value, edit):
    if value.ndim != 3 or value.shape != edit.shape:
        raise ValueError("One value and edit per request")
    cross = (value.unsqueeze(-1) * edit.unsqueeze(-2)).flatten(2)
    return unit(torch.cat((torch.ones_like(value[:, :, :1]), value, edit, cross), 2))


def crossed(states):
    return design(states[:, :, -1], states[:, :, -2])


def before(x, gate, role):
    return design(g.select(x, gate, role), x[:, None, 6].expand(-1, 2, -1))


def hard(q):
    return torch.where(q > 0, 1.0, -1.0).to(q)


def read(train, query, target):
    return query @ b.train_read(train, target)


def replay(net, v, x, gate, head, expected):
    target = v.forced.gather(1, v.role)
    mask = (v.tools[:, None] == 0) & (torch.arange(2) == 0)

    def evaluate(events):
        r = b.roles(events, v.tools)
        slots = write(x, gate, r)
        h = b.suffix(net, slots)
        return slots, h, crossed(h) @ head

    a, updated, undo, again = [
        evaluate(b.revise(v.events) if flag else v.events)
        for flag in (False, True, False, True)
    ]
    if not b.identical(expected, a[2]):
        raise ArithmeticError("Original replay changed")
    for original, changed, back, redo in zip(a, updated, undo, again, strict=True):
        if not (
            b.identical(original[~mask], changed[~mask])
            and b.identical(original, back)
            and b.identical(changed, redo)
        ):
            raise ArithmeticError("Revision escaped its scope or failed to restore")
    if not all(
        b.identical(x0[:, :, :-1], x1[:, :, :-1])
        for x0, x1 in zip(a[:2], updated[:2], strict=True)
    ):
        raise ArithmeticError("A later role changed an earlier state")
    need = (target[:, 0] != target[:, 1])[:, None]
    moved = (a[2] > 0) != (updated[2] > 0)
    revised = v.forced.gather(1, 1 - v.role) > 0
    old = (a[2] > 0) == revised
    new = (updated[2] > 0) == revised
    return {
        "rows": int(mask.sum()),
        "writes": int((a[0][mask] != updated[0][mask]).flatten(1).any(1).sum()),
        "states": int((a[1][mask] != updated[1][mask]).flatten(1).any(1).sum()),
        "scores": int((a[2][mask] != updated[2][mask]).sum()),
        "required": int((mask & need).sum()),
        "movedRequired": int((mask & need & moved).sum()),
        "unwanted": int((mask & ~need & moved).sum()),
        "fixed": int((mask & ~old & new).sum()),
        "lost": int((mask & old & ~new).sum()),
    }


def trial(seed):
    cfg, w, _ = fixture(seed)
    net = Dory(cfg, w, recurrent)
    direct = Dory(cfg, w, parallel)
    t, v = b.scene(seed, 0), b.scene(seed, 1)
    r = torch.cat((b.roles(t.events, t.tools), b.roles(v.events, v.tools)))
    target = t.forced.gather(1, t.role)
    n = len(t.x)
    x = torch.cat((t.x, v.x))
    first = net.layer(x, 0)
    second = net.layer(net.layer(first, 1), 2)
    fourth = net.layer(net.layer(second, 3), 4)
    scores = {}
    selectors = {}
    for level, h in zip(b.LEVELS, (x, first, second, fourth), strict=True):
        q, s, discrete = g.fit(h, t.forced, t.tools)
        selectors[level] = q[n:]
        scores[level + "_direct"] = s[n:].gather(1, r[n:])
        scores[level + "_binary"] = discrete[n:].gather(1, r[n:])
        for key, selector in (("ridge", q), ("hardRidge", hard(q))):
            design_rows = before(h, selector, r)
            scores[level + "_" + key] = read(design_rows[:n], design_rows[n:], target)
        if level == "l0":
            gate = q

    state = write(first, gate, r)
    if not b.identical(crossed(state), before(first, gate, r)):
        raise ArithmeticError("Pre-suffix direct feature mismatch")
    train = b.suffix(net, state[:n])
    valid = b.suffix(net, state[n:])
    head = b.train_read(crossed(train), target)
    scores["internal"] = crossed(valid) @ head
    scores["triangle"] = crossed(b.suffix(direct, state[n:])) @ head
    gap = float((scores["internal"] - scores["triangle"]).abs().max())
    if gap > b.TOL or not torch.equal(scores["internal"] > 0, scores["triangle"] > 0):
        raise ArithmeticError("Triangular read failed")

    def with_role(selector, role):
        return crossed(b.suffix(net, write(first[n:], selector, role))) @ head

    scores["hardWrite"] = with_role(hard(gate[n:]), r[n:])
    scores["opposite"] = with_role(gate[n:], 1 - r[n:])
    scores["mean"] = with_role(torch.zeros_like(gate[n:]), r[n:])
    unedited = second[:, None].expand(-1, 2, -1, -1)
    scores["removed"] = crossed(unedited[n:]) @ head
    scores["unmodified"] = read(crossed(unedited[:n]), crossed(unedited[n:]), target)
    post = before(second, gate, r)
    scores["post"] = read(post[:n], post[n:], target)
    augmented = unit(torch.cat((post, crossed(unedited)), 2))
    scores["output"] = read(augmented[:n], augmented[n:], target)

    # Reveal validation outcomes and true physical order for scoring only.
    y = v.forced.gather(1, v.role)
    if any(not z.isfinite().all() or z.shape != y.shape for z in scores.values()):
        raise ArithmeticError("Invalid score")
    choices = {key: q.gt(0) == v.order.eq(0) for key, q in selectors.items()}
    correct = (scores["internal"] > 0) == (y > 0)
    selection = {k: int(z.sum()) for k, z in choices.items()}
    success = choices["l0"]
    conditional = {
        "correctSelectionHits": int(correct[success].sum()),
        "wrongSelectionHits": int(correct[~success].sum()),
        "correctSelectionErrors": int((~correct[success]).sum()),
        "wrongSelectionErrors": int((~correct[~success]).sum()),
    }
    edits = replay(net, v, first[n:], gate[n:], head, scores["internal"])
    measures = {key: b.metric(value > 0, y) for key, value in scores.items()}
    comparisons = {
        key: b.compare(scores["internal"] > 0, z > 0, y, v.correction, v.order)
        for key, z in scores.items()
        if key != "internal"
    }
    wins = {
        key: all(measures["internal"][m] > measures[key][m] for m in b.METRICS)
        and row["minTool"] > 0
        and row["minSituation"] > 0
        for key, row in comparisons.items()
    }
    return {
        "measures": measures,
        "comparisons": comparisons,
        "wins": wins,
        "pass": all(wins.values()),
        "correctMarkers": selection,
        "conditional": conditional,
        "edits": edits,
        "triangularError": gap,
    }


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = {}
    measures = {}
    groups = {k: Counter() for k in ("correctMarkers", "conditional", "edits", "wins")}
    for seed in SEEDS:
        row = trial(seed)
        for k, values in row["measures"].items():
            measures.setdefault(k, Counter()).update(values)
        for k, group in groups.items():
            group.update(row[k])
        results[str(seed)] = row
    return {
        "seeds": results,
        "measures": measures,
        **groups,
        "restoration": True,
        "strictPass": all(item["pass"] for item in results.values()),
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
