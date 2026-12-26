"""RUBIDIUM. Correct an already committed learned memory, then ask four questions."""

import json
import sys
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_iridium as i
import torch

c = i.c
m = i.m
t = i.t


def flip(z, index):
    return z[:index] + (-z[index],) + z[index + 1 :]


def trace(z, index, y, w):
    book = m.Ledger(z, w)
    matrix = book.matrix
    ptr = matrix.data_ptr()
    data = {}

    def record(k, truth, extra=0):
        if book.matrix is not matrix or ptr != book.matrix.data_ptr():
            raise ArithmeticError("replaced storage")
        sums = i.sums(truth, extra)
        if book.sums != sums or book.resolve(6) != book.events[4]:
            raise ArithmeticError("provenance")
        events = book.events
        if tuple(e.first * e.second for e in events[:6]) != truth:
            raise ArithmeticError("stale pair")
        if len(events) != 7 + bool(extra):
            raise ArithmeticError("length")
        data[k] = (matrix.clone(), sums)

    revised = flip(z, index)
    book.copy()
    record("old", z)
    book.flip(index)
    record("edit", revised)
    book.undo()
    record("undo", z)
    book.redo()
    record("redo", revised)
    book.append_j(y)
    record("fresh", revised, y)
    book.undo()
    record("withdraw", revised)
    book.redo()
    record("restore", revised, y)
    if book.updates != 6 or tuple(e.first * e.second for e in book.original) != z:
        raise ArithmeticError("journal")
    return data


def diff(x, y):
    d = float((x - y).abs().max())
    if not d <= t.TOL:
        raise ArithmeticError("state mismatch")
    return d


def changes(a, b):
    return [int(x) for x in ((a >= 0) != (b >= 0)).sum(0)]


def check(stack, records, key, w):
    matrix = torch.stack([r[key][0] for r in records])
    sums = [r[key][1] for r in records]
    rebuild = c.matrix(m.features(sums), w)
    scores = c.head(t.read(stack, matrix, 0), w)
    literal = c.head(t.read(stack, rebuild, 0), w)
    direct = c.head(t.read(stack, matrix, 0, True), w)
    return (
        matrix,
        scores,
        torch.tensor([s[2] == 0 for s in sums]),
        {
            "matrix": diff(matrix, rebuild),
            "rebuild": i.verify(scores, literal),
            "exact": i.verify(scores, direct),
        },
    )


@torch.no_grad()
def audit(model):
    seed = model["seed"]
    w = torch.tensor(model["weights"]["site0"], dtype=t.DT)
    coeff = w[:144].view(6, 24)
    stack = t.make(seed)
    original = tuple(k.state.clone() for k in stack.prev)
    other = m.Ledger(i.Z[9], coeff)
    baseline = other.matrix.clone()
    design = list(product(i.Z, range(6), (-1, 1)))
    records = [trace(z, j, y, coeff) for z, j, y in design]
    if not torch.equal(other.matrix, baseline):
        raise ArithmeticError("other memory changed")
    out = {k: check(stack, records, k, w) for k in records[0]}
    rollback = {}
    for name, ref in (
        ("undo", "old"),
        ("redo", "edit"),
        ("withdraw", "edit"),
        ("restore", "fresh"),
    ):
        a, b = out[name], out[ref]
        if not torch.equal(a[2], b[2]):
            raise ArithmeticError("selection")
        rollback[name] = {"matrix": diff(a[0], b[0]), "score": i.verify(a[1], b[1])}
    before, after, fresh = [out[k][1] for k in ("old", "edit", "fresh")]
    x, y = out["old"][2], out["edit"][2]
    source = torch.tensor([r == flip(z, j)[4] for z, j, r in design])
    columns = {}
    for k in range(3):
        select = torch.tensor([j // 2 == k for _, j, _ in design])
        columns[m.SOURCES[k]] = {
            "rows": int(select.sum()),
            "gates": int(((x != y) & select).sum()),
            "edited": changes(before[select], after[select]),
            "fresh": changes(after[select], fresh[select]),
            "selected": changes(after[select & y], fresh[select & y]),
        }
    cold = t.read(stack, torch.zeros(1, 4, 3, 2, dtype=t.DT), 0)[0]
    if any(
        not torch.equal(h.state, v) for h, v in zip(stack.prev, original, strict=True)
    ):
        raise ArithmeticError("unrelated prefix changed")
    return {
        "seed": seed,
        "rows": len(design),
        "edits": len(i.Z) * 6,
        "sources": columns,
        "selected_before": int(x.sum()),
        "selected_after": int(y.sum()),
        "copy_vs_fresh_same_value": changes(after[source], fresh[source]),
        "errors": {k: v[3] for k, v in out.items()},
        "rollback": rollback,
        "clean": diff(cold, t.baseline(stack)),
        "unrelated": diff(other.matrix, baseline),
    }


if __name__ == "__main__":
    t.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(x["seed"] for x in models) != c.SEEDS:
        raise ValueError("training seeds")
    print(json.dumps([audit(mo) for mo in models], sort_keys=True, allow_nan=False))
