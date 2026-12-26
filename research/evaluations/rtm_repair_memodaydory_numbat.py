"""NUMBAT. Repair a matching greedy prefix, then regenerate after divergence."""

import json
from collections import Counter

import rtm_repair_memodaydory_lemur as l
import rtm_repair_memodaydory_zebu as z
import torch

TOL = 1e-10
HELD = 3


def select(item, rows):
    """Select rows of a tensor or a nested tuple of cache/frame records."""
    if item is None:
        return None
    if torch.is_tensor(item):
        return item.index_select(0, rows)
    fields = [select(value, rows) for value in item]
    return tuple(fields) if type(item) is tuple else type(item)(*fields)


def combine(left, right, order):
    """Restore the original batch order, keeping both inputs immutable."""
    if left is None and right is None:
        return None
    if torch.is_tensor(left):
        return torch.cat((left, right), 0).index_select(0, order)
    fields = [combine(x, y, order) for x, y in zip(left, right, strict=True)]
    return tuple(fields) if type(left) is tuple else type(left)(*fields)


def restore(stack, site, prior, j, prev, rows):
    """The transient read is at t=0. By t=4 the convolution tail has rejoined."""
    caches = select(prior.caches[j], rows)
    frame = select(prior.frames[j], rows)
    if site == 4:
        return caches, frame
    delta = select(prev[-1].state, rows) - select(prior.caches[j - 1][-1].state, rows)
    state = frame.cache.state + z.transport(delta, frame)
    cache = frame.cache._replace(state=state)
    hidden = l.g.emit(stack.nets[-1], 4, frame.x, frame.u, frame.q, state, Counter())
    return (*caches[:-1], cache), frame._replace(cache=cache, hidden=hidden)


@torch.no_grad()
def repair(stack, prior, site, effect, direct=False):
    """Never rejoin an old path merely because a later token happens to match."""
    n, steps = prior.ids.shape
    if site not in (2, 4) or not torch.equal(prior.ids[:, 1:], prior.choices[:, :-1]):
        raise ValueError("expected a free-running prior and an allowed edit site")
    word = prior.ids[:, 0]
    prev = l.initial(stack, n)
    live = torch.ones(n, dtype=torch.bool)
    ids, choices, frames, caches = [], [], [], []
    used = torch.zeros(n, dtype=torch.long)
    for j in range(steps):
        ids.append(word)
        same = live.nonzero().flatten()
        if j < z.TAPS or not len(same):
            prev, frame = l.step(
                stack, prev, word, site, effect if j == 0 else None, direct
            )
        else:
            used[same] += 1
            matched = restore(stack, site, prior, j, prev, same)
            if len(same) == n:
                prev, frame = matched
            else:
                other = (~live).nonzero().flatten()
                fresh = l.step(
                    stack, select(prev, other), word[other], site, None, direct
                )
                order = torch.cat((same, other)).argsort()
                prev, frame = combine(matched, fresh, order)
        frames.append(frame)
        caches.append(prev)
        word = l.logits(stack, frame.hidden).argmax(dim=-1)
        choices.append(word)
        # A mismatch at j invalidates the old path starting at input j+1.
        live[same] = word[same] == prior.choices[same, j]
    return l.Trace(torch.stack(ids, 1), torch.stack(choices, 1), frames, caches), used


def subset(trace, rows):
    return l.Trace(
        trace.ids[rows],
        trace.choices[rows],
        [select(x, rows) for x in trace.frames],
        [select(x, rows) for x in trace.caches],
    )


def final_errors(x, y):
    fields = {"hidden": (x.frames[-1].hidden, y.frames[-1].hidden)}
    for site, a, b in zip((0, 2, 4), x.caches[-1], y.caches[-1], strict=True):
        fields[f"state_{site}"] = (a.state, b.state)
        fields[f"tail_{site}"] = (a.tail, b.tail)
    out = {}
    for name, (a, b) in fields.items():
        errors = (a - b).abs().flatten(1).amax(1)
        if not torch.isfinite(errors).all():
            raise ArithmeticError("nonfinite final error")
        out[name] = {"max_abs": float(errors.max()), "rows": int((errors > TOL).sum())}
    return out


def check(prior, new, used, full, stale):
    exact = l.compare(new, full)
    first = l.first(prior.choices, new.choices)
    steps = new.ids.size(1)
    if not torch.equal(first, l.first(prior.choices, stale.choices)):
        raise ArithmeticError("first changed answer depends on future inputs")
    valid = (first + 1).clamp(max=steps)
    if not torch.equal(valid, l.first(prior.ids, new.ids)):
        raise ArithmeticError("invalid branch point")
    if not torch.equal(used, (valid - z.TAPS).clamp(min=0)):
        raise ArithmeticError("reused steps outside the matching prefix")
    wrong = stale.choices != new.choices
    if (wrong & (torch.arange(steps)[None, :] < valid[:, None])).any():
        raise ArithmeticError("fixed and generated choices differ before branching")
    return {
        "first_changed": torch.bincount(first, minlength=steps + 1).tolist(),
        "changed_choices": int((prior.choices != new.choices).sum()),
        "different_inputs": int((prior.ids != new.ids).sum()),
        "reused_steps": int(used.sum()),
        "full_steps": int(new.ids.numel() - used.sum()),
        "regenerated_after_split": int((steps - valid).sum()),
        "full_max_abs": exact,
        "full_final": final_errors(new, full),
        "stale_choices": int(wrong.sum()),
        "stale_rows": int(wrong.any(1).sum()),
        "stale_last_choices": int(wrong[:, -1].sum()),
        "stale_final": final_errors(new, stale),
    }


@torch.no_grad()
def cycle(stack, site, old, edited, held, direct):
    original = l.drive(stack, site, old, direct=direct)
    traces = {"original": original}
    prior = original
    report = {}
    for action, effect in (("correct", edited), ("withdraw", old), ("reapply", edited)):
        # The repaired trajectory, never the fresh oracle, seeds the next edit.
        new, used = repair(stack, prior, site, effect, direct)
        full = l.drive(stack, site, effect, direct=direct)
        stale = l.drive(stack, site, effect, fixed=prior.ids, direct=direct)
        row = check(prior, new, used, full, stale)
        if action != "correct":
            reference = original if action == "withdraw" else traces["correct"]
            row["restored_max_abs"] = l.compare(reference, new)
        if held is not None:
            row["held_max_abs"] = l.compare(subset(original, held), subset(new, held))
        report[action] = row
        traces[action] = prior = new
    return traces, report


def evaluate():
    cases = []
    for seed in l.SEEDS:
        stack = l.t.make(seed)
        old, edited = l.effects(seed), l.effects(seed, edit=True)
        for site in (2, 4):
            for tool in (None, HELD):
                target = edited.clone()
                held = None
                if tool is not None:
                    held = torch.arange(8 * tool, 8 * (tool + 1))
                    target[held] = old[held]
                matrix, a = cycle(stack, site, old, target, held, False)
                direct, b = cycle(stack, site, old, target, held, True)
                cases.append(
                    {
                        "seed": seed,
                        "site": site,
                        "held_tool": tool,
                        "matrix": a,
                        "direct": b,
                        "matrix_vs_direct": {
                            key: l.compare(matrix[key], direct[key]) for key in matrix
                        },
                    }
                )
    return {
        "tol": TOL,
        "steps": l.STEPS,
        "rows_per_case": 32,
        "first_changed": "Histogram by choice index. Last bin means no split.",
        "reused_steps": "Matching inputs from t=4. Layer 2 transports state differences and rereads. Layer 4 reuses clean frames.",
        "full_steps": "Complete steps including the initial four. Regeneration after split can overlap those four.",
        "cases": cases,
    }


if __name__ == "__main__":
    l.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
