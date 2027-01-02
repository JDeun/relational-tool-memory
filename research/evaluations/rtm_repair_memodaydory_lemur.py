"""LEMUR. Locate the first greedy divergence after a transient question edit."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_gaur as a
import torch

t = a.t
g = a.g
SEEDS = (1824101, 1824102, 1824103)
STEPS = 24
EMBED = "model.embed_tokens.weight"


class Trace(NamedTuple):
    ids: torch.Tensor
    choices: torch.Tensor
    frames: list[a.Frame]
    caches: list[tuple]


def tokens():
    return torch.arange(8, 16).repeat(4)


def summarize(records, edit):
    sums = records.sum(1)
    if edit:
        sums = sums - 2 * records[:, :3].sum(1)
    delta = torch.zeros((4, 4, 2), dtype=t.DT)
    delta[:, 0] = sums / 10
    return delta.repeat_interleave(8, dim=0)


def effects(seed, edit=False):
    rng = torch.Generator(device="cpu").manual_seed(seed + 100)
    records = torch.randint(2, (4, 8, 2), generator=rng).to(t.DT) * 2 - 1
    return summarize(records, edit)


def initial(stack, n):
    return tuple(t.expand(cache, n) for cache in stack.prev)


def logits(stack, hidden):
    return hidden @ stack.ctx.net.w[EMBED].T


def step(stack, prev, word, site, effect=None, direct=False):
    if site not in (2, 4):
        raise ValueError("expected layer 2 or 4")
    x = stack.ctx.net.w[EMBED][word]
    count = Counter()
    kind = "direct" if direct else "matrix"
    saved = []
    for j, h in enumerate((0, 2)):
        net = stack.nets[j]
        cache, u, q = g.project(net, prev[j], x, count)
        saved.append(cache)
        delta = effect if h == site else None
        x = g.emit(net, h, x, u, q, cache.state, count, delta, kind)
    frame = a.step(stack.nets[2], prev[2], x, effect if site == 4 else None, direct)
    return (*saved, frame.cache), frame


@torch.no_grad()
def drive(stack, site, effect, fixed=None, direct=False):
    word = tokens()
    if fixed is not None and fixed.shape != (len(word), STEPS):
        raise ValueError("expected 32 fixed input sequences of length 24")
    prev = initial(stack, len(word))
    ids, choices, frames, caches = [], [], [], []
    for i in range(STEPS):
        if fixed is not None:
            word = fixed[:, i]
        ids.append(word)
        prev, frame = step(stack, prev, word, site, effect if i == 0 else None, direct)
        frames.append(frame)
        caches.append(prev)
        word = logits(stack, frame.hidden).argmax(dim=-1)
        choices.append(word)
    return Trace(torch.stack(ids, 1), torch.stack(choices, 1), frames, caches)


def first(left, right):
    """Return the earliest changed choice or the sequence length for no change."""
    changed = left != right
    return torch.where(changed.any(1), changed.long().argmax(1), left.size(1))


def compare(left, right):
    if not torch.equal(left.ids, right.ids) or not torch.equal(
        left.choices, right.choices
    ):
        raise ArithmeticError("matrix and direct token paths disagree")
    pairs = zip(left.frames, right.frames, strict=True)
    errors = [a.compare(x, y) for x, y in pairs]
    peaks = {key: max(row[key] for row in errors) for key in errors[0]}
    # Layer 4 is already checked in a.compare. Check the two lower caches too.
    for j in (0, 1):
        err = max(
            float(g.s.differences(x, y).max())
            for p, q in zip(left.caches, right.caches, strict=True)
            for x, y in zip(p[j], q[j], strict=True)
        )
        if err > a.TOL:
            raise ArithmeticError("lower caches differ")
        peaks[f"cache_{2 * j}"] = err
    return peaks


def audit(stack, seed, site):
    old, new = effects(seed), effects(seed, edit=True)
    original = drive(stack, site, old)
    changed = drive(stack, site, new)
    fixed = drive(stack, site, new, fixed=original.ids)
    branch = first(original.choices, changed.choices)
    if not torch.equal(branch, first(original.choices, fixed.choices)):
        raise ArithmeticError("first divergence cannot depend on later inputs")
    later = (branch > 0) & (branch < STEPS)
    if site == 4 and later.any():
        raise ArithmeticError(
            "terminal question read altered a later identical-input path"
        )
    errors = {}
    for name, trace, delta, ids in (
        ("original", original, old, None),
        ("corrected", changed, new, None),
        ("fixed", fixed, new, original.ids),
    ):
        errors[name] = compare(trace, drive(stack, site, delta, fixed=ids, direct=True))
    return {
        "seed": seed,
        "site": site,
        "first_changed": torch.bincount(branch, minlength=STEPS + 1)[:STEPS].tolist(),
        "later_after_same_first": int(later.sum()),
        "unchanged": int((branch == STEPS).sum()),
        "changed_choices_free": int((original.choices != changed.choices).sum()),
        "changed_choices_fixed": int((original.choices != fixed.choices).sum()),
        "fixed_vs_free": int((fixed.choices != changed.choices).sum()),
        "max_abs": errors,
    }


def evaluate():
    cases = []
    for seed in SEEDS:
        stack = t.make(seed)
        for site in (2, 4):
            cases.append(audit(stack, seed, site))
    return {"steps": STEPS, "rows_per_case": 32, "tol": a.TOL, "cases": cases}


if __name__ == "__main__":
    t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
