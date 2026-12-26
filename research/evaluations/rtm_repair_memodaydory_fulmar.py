"""FULMAR. Repair a stochastic continuation from a single immutable anchor."""

import json

import rtm_repair_memodaydory_skua as s
import torch

r = s.r
l = s.l
SEEDS = (1835101, 1835102, 1835103)
PHASES = (("edit", 3), ("undo", 0), ("redo", 3))


def lower(bound):
    if not bool(((bound >= 0) & (bound <= s.CAP)).all()):
        raise ValueError("invalid bound")
    y = bound.half()
    y = torch.where(y.double() > bound, torch.nextafter(y, torch.zeros_like(y)), y)
    if not bool((y.double() <= bound).all()):
        raise ArithmeticError("unsafe rounding")
    return y


def anchor(stack, seed, noise, temp, direct):
    base = r.prefill(stack, seed, 0, direct)
    orig = s.path(stack, base, noise, temp, direct, True)
    radii = orig.radii["sample"]
    cut = lower(torch.stack([radii[:, k:].amin(1) for k in r.CUTS], 1))
    saved = r.Saved(orig.tokens, orig.final, base[-1].state, orig.op, cut)
    storage = sum(
        v.numel() * v.element_size() for v in (saved.start, saved.op, saved.cuts)
    )
    if storage != 490 * len(noise):
        raise ArithmeticError("unexpected storage")
    return saved


def advance(stack, prev, noise, temp, direct, start, end, word):
    tokens = []
    for j in range(start, end):
        prev, frame = l.step(stack, prev, word, 2, None, direct)
        word = s.sample(l.logits(stack, frame.hidden) / temp, noise[:, j])
        tokens.append(word)
    return prev, tokens, word


def replay(stack, prior, noise, temp, direct, base):
    delta = prior[-1].state - base.start
    norm = delta.flatten(1).norm(dim=-1)
    b = r.earliest(norm, base.cuts.double())
    output = base.tokens.clone()
    final = tuple(
        f._replace(state=torch.empty_like(f.state), tail=torch.empty_like(f.tail))
        for f in prior
    )
    generated = success = 0
    for k in (*r.CUTS, s.STEPS):
        rows = torch.where(b == k)[0]
        if not len(rows):
            continue
        word = torch.full((len(rows),), 3, dtype=torch.long)
        caches, tok, word = advance(
            stack, r.n.select(prior, rows), noise[rows], temp, direct, 0, k, word
        )
        generated += len(rows) * k
        if tok:
            output[rows, :k] = torch.stack(tok, 1)
        ok = (output[rows, :k] == base.tokens[rows, :k]).all(1) & (k < s.STEPS)
        keep = rows[ok]
        if len(keep):
            success += len(keep)
            r.write_cache(final, keep, r.endpoint(base, keep, delta))
        left = torch.where(~ok)[0]
        if len(left):
            targets = rows[left]
            again, last, _ = advance(
                stack,
                r.n.select(caches, left),
                noise[targets],
                temp,
                direct,
                k,
                s.STEPS,
                word[left],
            )
            generated += len(left) * (s.STEPS - k)
            if last:
                output[targets, k:] = torch.stack(last, 1)
            r.write_cache(final, targets, again)
    return (output, final), {
        "b": b.tolist(),
        "changed": (norm > s.EPS).tolist(),
        "generated": generated,
        "success": success,
    }


def check(stack, seed, mode, temp, noise, direct, refs):
    base = anchor(stack, seed, noise, temp, direct)
    original = (base.tokens, base.final)
    phases = {}
    if direct:
        r.compare(original, refs["original"])
    else:
        refs["original"] = original
    # Only 'base' and revised evidence are arguments to the replay algorithm.
    # Keep full replays and cross-path references solely for verification.
    for phase, changes in PHASES:
        prior = r.prefill(stack, seed, changes, direct)
        result, record = replay(stack, prior, noise, temp, direct, base)
        full = s.path(stack, prior, noise, temp, direct)
        record["first"] = l.first(base.tokens, full.tokens).tolist()
        errors = [r.compare(result, (full.tokens, full.final))]
        held = torch.arange(224, 256)
        errors.append(r.compare(r.n.select(result, held), r.n.select(original, held)))
        if phase == "undo":
            errors.append(r.compare(result, original))
        if phase == "edit":
            edited = result
        if phase == "redo":
            errors.append(r.compare(result, edited))
        if direct:
            errors.append(r.compare(result, refs[phase]))
        else:
            refs[phase] = result
        record["max_abs"] = max(errors)
        phases[phase] = record
    return {
        "seed": seed,
        "mode": mode,
        "temp": temp,
        "direct": direct,
        "phases": phases,
    }


@torch.no_grad()
def evaluate():
    cases = []
    for seed in SEEDS:
        stack = l.t.make(seed)
        for mode in s.MODES:
            noise = s.draws(seed, mode)
            for temp in s.TEMPS:
                refs = {}
                for direct in (False, True):
                    cases.append(check(stack, seed, mode, temp, noise, direct, refs))
    return {"cases": cases, "cache_bytes_per_row": 490, "tol": s.EPS}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False))
