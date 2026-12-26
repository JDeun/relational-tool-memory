"""AMBER. Replay corrections to a gated, two-layer verification memory."""

import json
import sys
from pathlib import Path
from typing import NamedTuple

import torch


class State(NamedTuple):
    early: torch.Tensor
    late: torch.Tensor
    strength: torch.Tensor
    prediction: torch.Tensor


def snapshot(result):
    return State(*(getattr(result, key).clone() for key in State._fields))


def edits(ids):
    """Change one bit, a verification observation or the source device."""
    slot = ids % 5
    for head in range(3):
        yield f"bit{head + 6}", head, ((ids // 5) ^ (4 >> head)) * 5 + slot
    for name, permutation in (
        ("flip", (0, 2, 1, 4, 3)),
        ("delete", (0, 0, 0, 0, 0)),
        ("move", (0, 3, 4, 1, 2)),
        ("move_flip", (0, 4, 3, 2, 1)),
    ):
        yield name, None, ids - slot + torch.tensor(permutation)[slot]
    yield "device", None, (ids + 40) % 80


def same(x, y):
    if not torch.equal(x, y):
        raise ArithmeticError("inconsistent edit or replay")


def patch(previous, clean, head, changed, probe):
    """Copy only affected writes from the reconstructed reference for this edit."""
    early, late, strength = (
        previous.early.clone(),
        previous.late.clone(),
        previous.strength.clone(),
    )
    if head is not None:
        early[changed, head] = clean.early[changed, head]
        strength[changed] = clean.strength[changed]
    late[probe, 3] = clean.late[probe, 3]
    # Equality here also rules out dependencies on any skipped row or head.
    same(early, clean.early)
    same(late, clean.late)
    same(strength, clean.strength)
    return early, late, strength


def delta(old, new):
    return {
        "max_abs": float((old - new).abs().max()),
        "scores": (old != new).sum(0).tolist(),
        "cause": ((old >= 0.5) != (new >= 0.5)).sum(0).tolist(),
    }


def changes(old, new):
    return int((old != new).reshape(len(old), -1).any(1).sum())


def replay(j, ids, ctx, t, initial):
    rows = []
    for name, head, other in edits(ids):
        changed = ids != other
        probe = changed & ((ids % 5 != 0) | (other % 5 != 0))
        previous = initial
        for step, target in enumerate((other, ids, other)):
            clean = j.distributed(ctx, j.features(target), t, "gated", mode="matrix")
            early, late, strength = patch(previous, clean, head, changed, probe)
            prediction = j.head(j.q.read(ctx, early, late), t)
            same(prediction, clean.prediction)
            previous = State(early, late, strength, prediction)
            if step == 0:
                corrected = snapshot(previous)
            else:
                expected = initial if step == 1 else corrected
                for x, y in zip(previous, expected, strict=True):
                    same(x, y)
        rows.append(
            {
                "edit": name,
                "cycles": int(changed.sum()),
                "early": changes(initial.early, corrected.early),
                "late": changes(initial.late, corrected.late),
                "strength": changes(initial.strength, corrected.strength),
                **delta(initial.prediction, corrected.prediction),
            }
        )
    return rows


@torch.no_grad()
def audit(j, model):
    ids = torch.arange(80)
    ctx = j.q.context(model["seed"], len(ids))
    x = j.features(ids)
    t = torch.tensor(model["weights"]["gated"], dtype=j.u.DT)
    initial = snapshot(j.distributed(ctx, x, t, "gated", mode="matrix"))
    same(initial.prediction, j.head(j.q.read(ctx, initial.early, initial.late), t))
    comparisons = {}
    for mode in ("literal", "exact"):
        y = j.distributed(ctx, x, t, "gated", mode=mode).prediction
        comparisons[mode] = delta(initial.prediction, y)
    rows = replay(j, ids, ctx, t, initial)
    cycles = sum(row["cycles"] for row in rows)
    return {
        "seed": model["seed"],
        "cycles": cycles,
        "checks": 3 * cycles,
        "edits": rows,
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    import rtm_repair_memodaydory_jade as j

    j.u.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            [audit(j, model) for model in models], sort_keys=True, allow_nan=False
        )
    )
