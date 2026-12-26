"""SHAULA. Correct belief in shared event identity while preserving past evidence."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_mintaka as m
import rtm_repair_memodaydory_ruchbah as r
import torch


def paths():
    for start, end in ((0, 0.5), (0.5, 1), (1, 0.5), (0.5, 0)):
        yield start, (end, start, end)


def flip(ids):
    return 5 * (ids // 5) + torch.tensor([0, 2, 1, 4, 3])[ids % 5]


def same(x, y):
    if not torch.equal(x, y):
        raise ArithmeticError("failed to restore")


def replace(mem, state, x, t):
    left, right = r.factors(t)
    delta = left[3:, :, None] * right[3:, None, :]
    state[:, 3] = mem.previous.state[:, 3] + (x[:, 3:] @ delta.reshape(8, 6)).reshape(
        -1, 3, 2
    )


@torch.no_grad()
def audit(book, model):
    t = torch.tensor(model["weights"]["matrix"], dtype=r.u.DT)
    ids = torch.arange(40)
    ctx = r.u.context(model["seed"], ids.to(r.u.DT))
    mem = ctx[1]
    reference = {}
    for p in (0, 0.5, 1):
        x = r.inputs(ids, p)
        state = r.store(mem, x, t)
        y = r.b.decode(ctx, state, t)
        compare = {
            key: m.changes(book, y, r.predict(ctx, x, t, key))
            for key in ("literal", "exact")
        }
        for mode, other in (("drop", ids - ids % 5), ("flip", flip(ids))):
            value = r.predict(ctx, r.inputs(other, p), t, "matrix")
            compare[mode] = m.changes(book, y, value)
        reference[p] = (state, y, compare)
    edits = []
    for start, order in paths():
        initial, y, _ = reference[start]
        state = initial.clone()
        for target in order:
            replace(mem, state, r.inputs(ids, target), t)
            same(state[:, :3], initial[:, :3])
            same(state[::5], initial[::5])
            same(state, reference[target][0])
            same(r.b.decode(ctx, state, t), reference[target][1])
        row = m.changes(book, y, reference[order[0]][1])
        count = int((state != initial).flatten(1).any(1).sum())
        edits.append({"start": start, "end": order[0], "changed": count, **row})
    return {
        "seed": model["seed"],
        "cycles": len(edits) * 40,
        "checks": 3 * len(edits) * 40,
        "edits": edits,
        "comparisons": {str(p): ref[2] for p, ref in reference.items()},
    }


if __name__ == "__main__":
    r.u.setup()
    book = m.z.compile_book()
    models = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            [audit(book, model) for model in models], sort_keys=True, allow_nan=False
        )
    )
