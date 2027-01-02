"""MERCURY. Revoke and replay the first observation of a copying control."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from typing import NamedTuple

import rtm_repair_memodaydory_granite as g
import rtm_repair_memodaydory_tin as t
import torch

SEEDS = (1702101, 1702102, 1702103)
TAPES = (((0, 0, 0), (1, 1, 0)), ((1, 0, 1), (0, 1, 0)))
COST = Q(1, 1024)
STAGES = ("original", "corrected", "undo", "redo")


class Revision(NamedTuple):
    before: int
    after: int


def versions(regular):
    """Append a correction, its reversal and the original correction again."""
    bit = regular[0]
    fix = Revision(bit, 1 - bit)
    history = [bit]
    for revision in (fix, Revision(fix.after, fix.before), fix):
        if history[-1] != revision.before:
            raise ValueError("stale correction")
        history.append(revision.after)
    return history


class Route(NamedTuple):
    calls: str
    replies: tuple
    selected: int


def execute(tree, first, fresh):
    """Only R shares its first result. Every replay starts at fresh index zero."""
    calls = ""
    replies = []
    stream = iter(fresh)
    while tree not in (0, 1):
        action, left, right = tree
        if action not in ("R", "F") or len(calls) >= t.BUDGET:
            raise ValueError("invalid request")
        bit = first if action == "R" else next(stream)
        calls += action
        replies.append(bit)
        tree = right if bit else left
    return Route(calls, tuple(replies), tree)


def verify(route, tree, first, fresh):
    """Reconstruct each reply from the request prefix, independently of the stream."""
    for j, (action, bit) in enumerate(zip(route.calls, route.replies, strict=True)):
        k = route.calls[:j].count("F")
        value = fresh[k] if action == "F" else first
        if tree[0] != action or value != bit:
            raise ArithmeticError("wrong tape index or branch")
        tree = tree[1 + value]
    if tree != route.selected:
        raise ArithmeticError("wrong terminal")


def records(model, rows):
    e = [Q(v, 1024) for v in model["rates"]]
    law = t.Law(e[:3], e[3], e[4])
    for i, h, b, quality, cue in rows:
        gain = Q((1 - 2 * b) * (model["m"][i][h] - 32), 32)
        _, policy = law.plan(gain, quality, COST)
        yield policy[cue]


def route_panel(trees, regular, fresh):
    versions_by_row = []
    for tree in trees:
        versions_by_row.append(
            tuple(execute(tree, first, fresh) for first in versions(regular))
        )
    routes = list(zip(*versions_by_row, strict=True))
    for first, group in zip(versions(regular), routes, strict=True):
        for tree, route in zip(trees, group, strict=True):
            verify(route, tree, first, fresh)
    original, corrected, undo, redo = routes
    if original != undo or corrected != redo:
        raise ArithmeticError("control replay")
    untouched = torch.tensor(["R" not in r.calls for r in original])
    pairs = list(zip(original, corrected, strict=True))
    if any(a != b for a, b in pairs if "R" not in a.calls):
        raise ArithmeticError("unobserved edit affected a path")
    masks = torch.tensor([[bool(z.selected) for z in group] for group in routes])
    stats = {
        "no_regular": int(untouched.sum()),
        "different_requests": sum(a.calls != b.calls for a, b in pairs),
        "different_observations": sum(a.replies != b.replies for a, b in pairs),
        "different_fresh_count": sum(
            a.calls.count("F") != b.calls.count("F") for a, b in pairs
        ),
        "switch": int((masks[0] != masks[1]).sum()),
        "stages": {
            name: {
                "R": sum(z.calls.count("R") for z in group),
                "F": sum(z.calls.count("F") for z in group),
                "read": sum(z.selected for z in group),
            }
            for name, group in zip(STAGES, routes, strict=True)
        },
    }
    return masks, untouched, stats


def answer(hidden, theta, question, base, mask):
    score = g.f.j.head(hidden, theta).gather(1, question[:, None]).flatten()
    return torch.where(mask, (score >= 0.5).long(), base)


def compare(a, b, mask):
    return {
        **g.diff(a[0][mask], b[0][mask]),
        "answers": int((a[1][mask] != b[1][mask]).sum()),
    }


def physical(a, plain, site, theta, x, question, base, masks, untouched):
    def effect(idx):
        return g.f.effects(x[idx], theta)

    states = []
    stored = 0.0
    for mask in masks:
        out = g.run(a, site, mask, effect, "matrix")
        if out.counts["intervene"] != int(mask.sum()):
            raise ArithmeticError("wrong read count")
        stored = max(stored, g.cache_error(out.stored, plain.stored))
        states.append((out.hidden, answer(out.hidden, theta, question, base, mask)))
        del out
    full = torch.ones_like(untouched)
    original, corrected, undo, redo = states
    return {
        "stored": stored,
        "change": compare(original, corrected, full),
        "unobserved": compare(original, corrected, untouched),
        "undo": compare(original, undo, full),
        "redo": compare(corrected, redo, full),
    }


def merge(aggregate, part):
    for label, data in part.items():
        if label == "stored":
            aggregate[label] = max(aggregate.get(label, 0.0), data)
            continue
        count = aggregate.setdefault(label, {"rows": 0, "answers": 0, "max_abs": 0.0})
        count["rows"] += data["rows"]
        count["answers"] += data["answers"]
        count["max_abs"] = max(count["max_abs"], data["max_abs"])


@torch.no_grad()
def audit(model):
    seed = model["seed"]
    rows = list(product(range(80), range(2), range(2), t.H, range(8)))
    i, h, b, _, _ = zip(*rows, strict=True)
    x = g.f.j.features(torch.tensor(i))
    question, base = torch.tensor(h), torch.tensor(b)
    trees = list(records(model, rows))
    size = 512
    a = g.prepare(seed, size)
    plain = g.run(a, 4, torch.zeros(size, dtype=torch.bool), None)
    tapes = []
    for k, (regular, fresh) in enumerate(TAPES):
        masks, untouched, summary = route_panel(trees, regular, fresh)
        sites = []
        for site in g.SITES:
            theta = torch.tensor(model["weights"][f"site{site}"], dtype=g.f.u.DT)
            metrics = {}
            for start in range(0, len(rows), size):
                sl = slice(start, start + size)
                merge(
                    metrics,
                    physical(
                        a,
                        plain,
                        site,
                        theta,
                        x[sl],
                        question[sl],
                        base[sl],
                        masks[:, sl],
                        untouched[sl],
                    ),
                )
            sites.append({"site": site, **metrics})
        tapes.append({"tape": k, **summary, "sites": sites})
    return {"seed": seed, "rows": len(rows), "tapes": tapes}


if __name__ == "__main__":
    g.f.u.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(v["seed"] for v in models) != SEEDS:
        raise ValueError("unexpected LEAD run")
    print(json.dumps([audit(v) for v in models], sort_keys=True, allow_nan=False))
