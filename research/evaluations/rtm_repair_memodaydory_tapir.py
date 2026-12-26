"""TAPIR. Replay several position-addressed, read-only corrections at layer 2."""

import json
from collections import Counter

import rtm_repair_memodaydory_gaur as a
import torch

t = a.t
g = a.g
SEEDS = (1822101, 1822102, 1822103)
LAYOUTS = ((1, 2, 3), (1, 4, 8), (1, 10, 24), (0, 15, 31))
EDITS = ((0, 2), (0, 1, 2))
HISTORY = (
    ((1, 1), (1, -1), (1, -1), (-1, -1)),
    ((-1, -1), (-1, 1), (-1, 1), (1, 1)),
    ((1, -1), (1, 1), (-1, 1), (-1, -1)),
)


def tokens(seed, layout):
    rng = torch.Generator(device="cpu").manual_seed(seed + 100)
    ids = torch.randint(12, 32, (32, 32), generator=rng)
    ids[:, list(layout)] = torch.arange(4, 7)
    return ids


def effects(layout, edit, rows):
    """Address by the scheduled tool, even if a continuation token is replaced."""
    if len(layout) != 3 or len(set(layout)) != 3 or not set(layout) <= set(range(32)):
        raise ValueError("expected three distinct time indices in 0..31")
    if len(set(edit)) != len(edit) or not set(edit) <= {0, 1, 2}:
        raise ValueError("each tool may be corrected once")
    records = torch.tensor(HISTORY, dtype=t.DT)
    for tool in edit:
        records[tool, 0].neg_()
    delta = torch.zeros((3, 4, 2), dtype=t.DT)
    delta[:, 0] = records.sum(1) / 6
    return {i: delta[tool].expand(rows, -1, -1) for tool, i in enumerate(layout)}


@torch.no_grad()
def drive(stack, ids, layout, edit=(), direct=False) -> list[a.Frame]:
    if ids.ndim != 2 or ids.size(1) != 32:
        raise ValueError("expected 32 steps")
    writes = effects(layout, edit, len(ids))
    prev = [t.expand(cache, len(ids)) for cache in stack.prev]
    kind = "direct" if direct else "matrix"
    count = Counter()
    frames = []
    for i, word in enumerate(ids.unbind(1)):
        x = stack.ctx.net.w["model.embed_tokens.weight"][word]
        for j, h in enumerate((0, 2)):
            net = stack.nets[j]
            prev[j], u, q = g.project(net, prev[j], x, count)
            # The correction only affects the read. Layer 2 keeps the clean update.
            delta = writes.get(i) if h == 2 else None
            x = g.emit(net, h, x, u, q, prev[j].state, count, delta, kind)
        frame = a.step(stack.nets[2], prev[2], x)
        frames.append(frame)
        prev[2] = frame.cache
    return frames


def compare(temporary, direct):
    errors = [
        a.compare(left, right) for left, right in zip(temporary, direct, strict=True)
    ]
    return {
        "all_steps": {key: max(row[key] for row in errors) for key in errors[0]},
        "final": {key: errors[-1][key] for key in ("state", "tail", "hidden")},
    }


def evaluate():
    cases = []
    for seed in SEEDS:
        stack = t.make(seed)
        for layout in LAYOUTS:
            ids = tokens(seed, layout)
            for edit in ((), *EDITS):
                temporary = drive(stack, ids, layout, edit)
                direct = drive(stack, ids, layout, edit, direct=True)
                cases.append(
                    {
                        "seed": seed,
                        "layout": layout,
                        "edit": edit,
                        "max_abs": compare(temporary, direct),
                    }
                )
    return {"steps": 32, "rows_per_case": 32, "tol": a.TOL, "cases": cases}


if __name__ == "__main__":
    t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
