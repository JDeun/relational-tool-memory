"""SHREW. Generate only after four fixed inputs and a single edited read."""

import json

import rtm_repair_memodaydory_lemur as l
import torch

SEEDS = (1825101, 1825102, 1825103, 1825104)
START = 4
STEPS = 20


def prefix(seed):
    rng = torch.Generator(device="cpu").manual_seed(seed + 200)
    return torch.randint(4, 32, (32, START), generator=rng).repeat(8, 1)


def summarize(records, n):
    if n not in (0, 2, 4):
        raise ValueError("expected zero, two, or four corrections per tool")
    sums = records.sum(1) - 2 * records[:, :n].sum(1)
    delta = torch.zeros((8, 4, 2), dtype=l.t.DT)
    delta[:, 0] = sums / 8
    return delta.repeat_interleave(32, 0)


def effects(seed, n=0):
    rng = torch.Generator(device="cpu").manual_seed(seed + 100)
    records = torch.randint(2, (8, 6, 2), generator=rng).to(l.t.DT) * 2 - 1
    return summarize(records, n)


@torch.no_grad()
def drive(stack, seed, n=0, direct=False) -> l.Trace:
    """Keep prefix choices at -1. Only the 16 generated positions are scored."""
    fixed = prefix(seed)
    delta = effects(seed, n)
    prev = l.initial(stack, len(fixed))
    ids = torch.empty((len(fixed), STEPS), dtype=torch.long)
    ids[:, :START] = fixed
    ids[:, START] = 3
    choices = torch.full_like(ids, -1)
    frames, caches = [], []
    for i in range(STEPS):
        prev, frame = l.step(
            stack, prev, ids[:, i], 2, delta if i == 0 else None, direct
        )
        caches.append(prev)
        frames.append(frame)
        if i >= START:
            choices[:, i] = l.logits(stack, frame.hidden).argmax(-1)
            if i + 1 < STEPS:
                ids[:, i + 1] = choices[:, i]
    return l.Trace(ids, choices, frames, caches)


def changes(old, new):
    old, new = old[:, START:], new[:, START:]
    branch = l.first(old, new)
    length = old.size(1)
    return {
        "first_changed": torch.bincount(branch, minlength=length + 1)[:length].tolist(),
        "unchanged": int((branch == length).sum()),
        "later_after_same_first": int(((branch > 0) & (branch < length)).sum()),
        "changed_tokens": int((old != new).sum()),
        "changed_rows_by_tool": (branch < length).reshape(8, 32).sum(1).tolist(),
    }


def audit(stack, seed):
    old = drive(stack, seed)
    baseline = l.compare(old, drive(stack, seed, direct=True))
    cases = []
    for n in (2, 4):
        new = drive(stack, seed, n)
        errors = l.compare(new, drive(stack, seed, n, direct=True))
        cases.append(
            {
                "flipped": n,
                "max_abs": errors,
                **changes(old.choices, new.choices),
            }
        )
    return {"seed": seed, "original_max_abs": baseline, "edits": cases}


def evaluate():
    return {
        "rows_per_case": 256,
        "generated_steps": list(range(START, STEPS)),
        "tol": l.a.TOL,
        "cases": [audit(l.t.make(seed), seed) for seed in SEEDS],
    }


if __name__ == "__main__":
    l.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
