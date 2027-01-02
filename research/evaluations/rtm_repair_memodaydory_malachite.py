"""MALACHITE. Replay a source correction through gated control and sparse reads."""

import json
import sys
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from pathlib import Path
from typing import NamedTuple

import rtm_repair_memodaydory_lithium as l
import rtm_repair_memodaydory_tin as t
import torch

SEEDS = (1712101, 1712102, 1712103)
RATES = (1.5, 2.5, 3.5, 4.5, 5.5, 6.5)
TAPES = (("000", "110"), ("111", "010"))
PRICE = Q(1, 1024)
TOL = 1e-10


def correct(rows, mask):
    """Flip the observation, not the target. Copies have no independent value."""
    out = rows.clone()
    out[mask, 3] *= -1
    out[mask & (rows[:, 0] == 1), 4] *= -1
    return out


def follow(tree, tape):
    calls = ""
    while tree not in (0, 1):
        action, lo, hi = tree
        if action not in ("R", "F") or len(calls) >= t.BUDGET:
            raise ValueError("invalid request")
        bit = tape[int(action == "F")][calls.count(action)]
        calls += action
        tree = hi if int(bit) else lo
    return calls, tree


def decisions(selected, last):
    """Canonical question A=0. Both possible external answers share a route."""
    base = torch.arange(2)
    return torch.where(selected[:, None], (last >= 0).long()[:, None], base)


class Trace(NamedTuple):
    first: torch.Tensor
    mask: torch.Tensor
    last: torch.Tensor
    answers: torch.Tensor
    paths: tuple
    stored: float


def evaluate(a, rows, gate, late, law, tape, plain):
    calls = []
    # Each plan already covers all eight cues for the same rounded gain.
    plan = cache(law.plan)

    def choose(first):
        selected = []
        for i, z in enumerate(first.tolist()):
            h = t.H[(i // 8) % 2]
            tree = plan(Q(round(64 * z), 128), h / 2, PRICE)[1][i % 8]
            path, bit = follow(tree, tape)
            calls.append(path)
            selected.append(bit)
        return torch.tensor(selected, dtype=torch.bool)

    out = l.run(a, rows, 0, gate, late, choose)
    if len(calls) != len(rows) or int(out.selected.sum()) != out.costs["late"]:
        raise ArithmeticError("inconsistent branch")
    err = l.g.cache_error(out.stored, plain)
    if err > TOL or not bool(
        torch.isfinite(out.first).all() & torch.isfinite(out.last).all()
    ):
        raise ArithmeticError("state or read failure")
    return Trace(
        out.first,
        out.selected,
        out.last,
        decisions(out.selected, out.last),
        tuple(calls),
        err,
    )


def compare(a, b):
    requests = torch.tensor([x != y for x, y in zip(a.paths, b.paths, strict=True)])
    delta = a.answers != b.answers
    return {
        "requests": requests,
        "switch": a.mask != b.mask,
        "open": ~a.mask & b.mask,
        "close": a.mask & ~b.mask,
        "both_flip": a.mask & b.mask & ((a.last >= 0) != (b.last >= 0)),
        "B0": delta[:, 0],
        "B1": delta[:, 1],
        "either": delta.any(1),
        "early": (a.first - b.first).abs(),
        "late": (a.last - b.last).abs(),
    }


def verify(a, b, mask):
    maxima = {}
    for key, values in compare(a, b).items():
        val = values[mask]
        if val.dtype == torch.bool:
            if bool(val.any()):
                raise ArithmeticError("unrestored decision " + key)
        else:
            maxima[key] = float(val.max())
            if maxima[key] > TOL:
                raise ArithmeticError("unrestored read " + key)
    return maxima


def accumulate(acc, base, edited, mask, changes):
    acc["rows"] += int(mask.sum())
    for name, values in changes.items():
        flags = values if values.dtype == torch.bool else values > TOL
        acc[name] += int(flags[mask].sum())
    for name, trace in (("before", base), ("after", edited)):
        acc[name + "_read"] += int(trace.mask[mask].sum())
        paths = Counter(trace.paths[i] for i in mask.nonzero().flatten().tolist())
        for action in ("R", "F"):
            acc[name + "_" + action] += sum(
                k.count(action) * v for k, v in paths.items()
            )


def audit(a, rows, gate, late, law, tape, plain):
    def run(x):
        return evaluate(a, x, gate, late, law, tape, plain)

    original = run(rows)
    allrows = torch.ones(len(rows), dtype=torch.bool)
    total = Counter()
    groups = {f"D{d}q{q}": Counter() for d in (0, 1) for q in (0, 1)}
    checks = {k: {"early": 0.0, "late": 0.0} for k in ("untouched", "undo", "redo")}
    stored = original.stored
    # Partition by x1, which is unchanged by every correction.
    for sign in (-1, 1):
        mask = rows[:, 1] == sign
        revised = correct(rows, mask)
        undone = correct(revised, mask)
        redone = correct(undone, mask)
        if not torch.equal(undone, rows) or not torch.equal(redone, revised):
            raise ArithmeticError("edit history")
        changed, undo, redo = map(run, (revised, undone, redone))
        stored = max(stored, changed.stored, undo.stored, redo.stored)
        for key, left, right, part in (
            ("untouched", original, changed, ~mask),
            ("undo", original, undo, allrows),
            ("redo", changed, redo, allrows),
        ):
            for field, value in verify(left, right, part).items():
                checks[key][field] = max(checks[key][field], value)
        changes = compare(original, changed)
        accumulate(total, original, changed, mask, changes)
        for d in (0, 1):
            for q in (0, 1):
                sub = mask & (rows[:, 0] == d) & (rows[:, 5] == q)
                accumulate(groups[f"D{d}q{q}"], original, changed, sub, changes)
    if (
        total["rows"] != len(rows)
        or total["B0"] + total["B1"] != total["switch"] + 2 * total["both_flip"]
    ):
        raise ArithmeticError("answer accounting")
    return {
        "tape": tape,
        "total": total,
        "groups": groups,
        "checks": checks,
        "stored": stored,
    }


@torch.no_grad()
def trial(model):
    seed = model["seed"]
    rows = l.grid(RATES).repeat_interleave(16, dim=0)
    a = l.g.prepare(seed, len(rows))
    law = t.Law()
    plain = l.g.run(a, 4, torch.zeros(len(rows), dtype=torch.bool), None).stored
    gate, late = [
        torch.tensor(model["weights"][k], dtype=l.DT) for k in ("gate0", "late")
    ]
    return {
        "seed": seed,
        "rows": len(rows),
        "tapes": [audit(a, rows, gate, late, law, tape, plain) for tape in TAPES],
    }


if __name__ == "__main__":
    l.g.f.u.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(m["seed"] for m in models) != SEEDS:
        raise ValueError("unexpected models")
    print(json.dumps([trial(m) for m in models], sort_keys=True, allow_nan=False))
