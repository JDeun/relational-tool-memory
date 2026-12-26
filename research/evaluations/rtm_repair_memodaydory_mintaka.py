"""MINTAKA. Correct one stored observation at a time, then undo and redo it."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import rtm_repair_memodaydory_megrez as m
import rtm_repair_memodaydory_zenith as z
import torch


def edits(ids):
    word, slot = ids // 5, ids % 5
    for head in range(3):
        yield head, (word ^ (4 >> head)) * 5 + slot
    for step in range(1, 5):
        yield 3, word * 5 + (slot + step) % 5


def overwrite(mem, state, x, t, head):
    # Reference the unmodified prefix to avoid accumulating numerical drift.
    left, right = m.factors(t)
    if head == 3:
        contributions = left[3:, :, None] * right[3:, None, :]
        delta = (x[:, 3:] @ contributions.reshape(4, 6)).reshape(-1, 3, 2)
    else:
        delta = x[:, head, None, None] * (left[head, :, None] * right[head, None, :])
    state[:, head] = mem.previous.state[:, head] + delta


def require_equal(a, b, reason):
    if not torch.equal(a, b):
        raise ArithmeticError(reason)


def changes(book, a, b):
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ArithmeticError("nonfinite score")
    altered = []
    for x, y in zip(a.T, b.T, strict=True):
        altered.append(
            sum(
                book.raw(Q(u)) != book.raw(Q(v))
                for u, v in zip(x.tolist(), y.tolist(), strict=True)
            )
        )
    return {
        "max_abs": float((a - b).abs().max()),
        "scores": (a != b).sum(0).tolist(),
        "cause": ((a >= 0.5) != (b >= 0.5)).sum(0).tolist(),
        "policy": altered,
    }


def restore(ctx, ids, state, t, scores, book):
    # All seven changes per row start from the original state.
    events = []
    mem = ctx[1]
    for head, target in edits(ids):
        working = state.clone()
        keep = [i for i in range(4) if i != head]
        for step, rows in enumerate((target, ids, target)):
            x = m.features(rows)
            overwrite(mem, working, x, t, head)
            require_equal(working[:, keep], state[:, keep], "unrelated heads")
            clean = m.write(mem, x, t)
            require_equal(working, clean, "full replay")
            actual = m.b.decode(ctx, working, t)
            require_equal(actual, m.b.decode(ctx, clean, t), "full score replay")
            if step == 0:
                after = working.clone()
                forecast = actual.clone()
            else:
                require_equal(working, state if step == 1 else after, "restored memory")
                require_equal(
                    actual, scores if step == 1 else forecast, "restored score"
                )
        delta = changes(book, scores, forecast)
        delta["state_rows"] = int((after != state).flatten(1).any(1).sum())
        events.append({"head": head, **delta})
    return events


@torch.no_grad()
def audit(item, book):
    seed = item["seed"]
    t = torch.tensor(item["weights"]["matrix"], dtype=m.u.DT)
    ids = torch.arange(40)
    x = m.features(ids)
    ctx = m.u.context(seed, x)
    state = m.write(ctx[1], x, t)
    scores = m.predict(ctx, x, t, "matrix")
    require_equal(scores, m.b.decode(ctx, state, t), "matrix decoder")
    comparisons = {
        k: changes(book, scores, m.predict(ctx, x, t, k))
        for k in ("exact", "literal", "drop", "flip", "remove", "reverse")
    }
    events = restore(ctx, ids, state, t, scores, book)
    return {
        "seed": seed,
        "edits": events,
        "restorations": len(events) * len(ids),
        "checks": 3 * len(events) * len(ids),
        "comparisons": comparisons,
    }


def study(path):
    models = json.loads(Path(path).read_text())
    if [row["seed"] for row in models] != list(range(1673101, 1673104)):
        raise ValueError("seed order")
    book = z.compile_book()
    return [audit(item, book) for item in models]


if __name__ == "__main__":
    m.u.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
