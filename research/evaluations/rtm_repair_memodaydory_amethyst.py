"""AMETHYST. Read signed evidence only after the unsigned question and controls."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_lithium as l
import rtm_repair_memodaydory_tin as t
import torch

SEEDS = (1712101, 1712102, 1712103)
RATES = (1.5, 2.5, 3.5, 4.5, 5.5, 6.5)
TAPES = (("000", "110"), ("101", "010"))
PRICE = Q(1, 1024)


def reverse(rows):
    """Pair rows by simultaneously flipping four signs, keeping all metadata."""
    keys = list(map(tuple, rows.tolist()))
    index = {key: i for i, key in enumerate(keys)}
    if len(index) != len(keys):
        raise ValueError("ambiguous reversal")
    return torch.tensor(
        [index[(row[0], *(-z for z in row[1:5]), *row[5:])] for row in keys]
    )


def follow(tree, tape):
    streams = {k: iter(v) for k, v in zip(("R", "F"), tape, strict=True)}
    actions = ""
    while tree not in (0, 1):
        name, zero, one = tree
        actions += name
        tree = one if int(next(streams[name])) else zero
    return tree, actions


def routes(first, law, tape):
    extras = tuple(product(t.H, range(len(t.CUES))))
    mask = []
    actions = []
    for i, v in enumerate(first.tolist()):
        h, cue = extras[i % len(extras)]
        tree = law.plan(Q(round(64 * v), 128), h / 2, PRICE)[1][cue]
        selected, calls = follow(tree, tape)
        mask.append(bool(selected))
        actions.append(calls)
    return torch.tensor(mask, dtype=torch.bool), actions


def paired(mask, signs, other):
    kept = mask & mask[other] & (torch.arange(len(mask)) < other)
    same = signs == signs[other]
    return {
        "selected_pairs": int(kept.sum()),
        "same_sign": int((kept & same).sum()),
        "opposite_sign": int((kept & ~same).sum()),
    }


def error(x, y):
    if not x.numel():
        return 0.0
    diff = float((x - y).abs().max())
    if not diff <= l.g.s.TOL:
        raise ArithmeticError("read tolerance")
    return diff


def audit(a, rows, other, plain, site, gate, late, law, tape, full):
    calls = []

    def choose(first):
        mask, actions = routes(first, law, tape)
        calls.append(actions)
        return mask

    selected = l.run(a, rows, site, gate, late, choose)
    direct = l.run(a, rows, site, gate, late, choose, "direct")
    mask = selected.selected
    n = int(mask.sum())
    changes = int((mask != mask[other]).sum())
    bits = selected.last >= 0
    diffs = {
        "reversal": changes,
        "route": int((mask != direct.selected).sum()),
        "direct": int(((bits != (direct.last >= 0)) & mask).sum()),
        "full": int(((bits != (full.last >= 0)) & mask).sum()),
        "controls": sum(x != y for x, y in zip(*calls, strict=True)),
        "control_reversal": sum(
            calls[0][i] != calls[0][j] for i, j in enumerate(other.tolist())
        ),
    }
    errors = {
        "reversal": error(selected.first, selected.first[other]),
        "early": error(selected.first, direct.first),
        "early_full": error(selected.first, full.first),
        "late": error(selected.last, direct.last),
        "late_full": error(selected.last[mask], full.last[mask]),
        "unselected": max(
            error(v.last[~mask], torch.zeros_like(v.last[~mask]))
            for v in (selected, direct)
        ),
        "stored": max(
            l.g.cache_error(plain.stored, v.stored) for v in (selected, direct, full)
        ),
    }
    if any(diffs.values()) or not max(errors.values()) <= l.g.s.TOL:
        raise ArithmeticError("selective read mismatch")
    for v in (selected, direct):
        if v.costs["early"] != len(rows) or v.costs["late"] != n:
            raise ArithmeticError("read counters")
    return {
        "site": site,
        "tape": tape,
        "selected": n,
        "R": sum(s.count("R") for s in calls[0]),
        "F": sum(s.count("F") for s in calls[0]),
        **paired(mask, bits, other),
        "bits": diffs,
        "errors": errors,
        "matrix": selected.costs,
        "direct": direct.costs,
        "full": full.costs,
    }


@torch.no_grad()
def trial(model):
    seed = model["seed"]
    base = l.grid(RATES)
    group = len(t.H) * len(t.CUES)
    rows = base.repeat_interleave(group, dim=0)
    other = (group * reverse(base)[:, None] + torch.arange(group)).flatten()
    a = l.g.prepare(seed, len(rows))
    plain = l.g.run(a, 4, torch.zeros(len(rows), dtype=torch.bool), None)
    law = t.Law()
    late = torch.tensor(model["weights"]["late"], dtype=l.DT)
    records = []
    for site in (0, 2):
        gate = torch.tensor(model["weights"][f"gate{site}"], dtype=l.DT)
        if gate.shape != (265,) or late.shape != (137,):
            raise ValueError("unrecognized read weights")
        full = l.run(
            a, rows, site, gate, late, lambda v: torch.ones_like(v, dtype=torch.bool)
        )
        for tape in TAPES:
            records.append(
                audit(a, rows, other, plain, site, gate, late, law, tape, full)
            )
    return {
        "seed": seed,
        "rows": len(rows),
        "tol": l.g.s.TOL,
        "plain": plain.counts,
        "cases": records,
    }


if __name__ == "__main__":
    l.g.f.u.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(m["seed"] for m in models) != SEEDS:
        raise ValueError("training seeds")
    print(json.dumps([trial(m) for m in models], sort_keys=True, allow_nan=False))
