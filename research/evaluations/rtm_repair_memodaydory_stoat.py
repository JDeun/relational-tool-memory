"""STOAT. Keep a final transfer and one or five radii, without a trajectory."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_lemur as l
import rtm_repair_memodaydory_numbat as n
import rtm_repair_memodaydory_shrew as s
import rtm_repair_memodaydory_tarsier as t
import rtm_repair_memodaydory_weasel as w
import rtm_repair_memodaydory_zebu as z
import torch

CUTS = (0, 1, 2, 4, 8)
SEEDS = tuple(range(1826101, 1826104))
TOL = 1e-10


class Saved(NamedTuple):
    tokens: torch.Tensor
    final: tuple
    start: torch.Tensor
    op: torch.Tensor
    cuts: torch.Tensor


def effects(seed, flipped):
    if flipped not in (0, 1, 3):
        raise ValueError("invalid number of corrections")
    rng = torch.Generator(device="cpu").manual_seed(seed + 100)
    evidence = torch.randint(2, (8, 6, 2), generator=rng).to(l.t.DT) * 2 - 1
    evidence[:7, :flipped].neg_()
    return s.summarize(evidence, 0)


def prefill(stack, seed, flipped, direct):
    ids = s.prefix(seed)
    delta = effects(seed, flipped)
    prev = l.initial(stack, len(ids))
    for j, word in enumerate(ids.unbind(1)):
        prev, _ = l.step(stack, prev, word, 2, delta if not j else None, direct)
    return prev


def advance(stack, caches, word, count, direct):
    out = []
    for _ in range(count):
        caches, frame = l.step(stack, caches, word, 2, None, direct)
        word = l.logits(stack, frame.hidden).argmax(1)
        out.append(word)
    return caches, out


def prepare(stack, seed, direct, cuts=CUTS):
    # Pass a singleton cuts tuple to retain exactly 61 auxiliary values per row.
    prev = prefill(stack, seed, 0, direct)
    start = prev[-1].state
    op = torch.eye(3, dtype=start.dtype).expand(*start.shape[:-1], 3)
    limits = start.new_full((len(start), len(cuts)), 16.0)
    tokens = []
    word = torch.full((len(start),), 3, dtype=torch.long)
    for j in range(16):
        prev, frame = l.step(stack, prev, word, 2, None, direct)
        word = l.logits(stack, frame.hidden).argmax(1)
        tokens.append(word)
        op = z.transport(op, frame)
        d = (op * t.query(frame)[..., None]).sum(-2)
        limit = w.radius(stack, frame, d)
        for k, b in enumerate(cuts):
            if j >= b:
                limits[:, k] = torch.minimum(limits[:, k], limit)
    return Saved(torch.stack(tokens, 1), prev, start, op, limits)


def earliest(norm, cuts):
    if cuts.shape != (len(norm), len(CUTS)) or not bool(
        (cuts[:, 1:] >= cuts[:, :-1]).all()
    ):
        raise ValueError("invalid suffix bounds")
    choices = torch.tensor(CUTS).expand(len(norm), -1)
    return torch.where(norm[:, None] < cuts, choices, 16).amin(1)


def write_cache(dest, rows, src):
    for a, b in zip(dest, src, strict=True):
        a.state[rows] = b.state
        a.tail[rows] = b.tail


def endpoint(base, rows, delta):
    saved = n.select(base.final, rows)
    st = saved[-1].state + base.op[rows] @ delta[rows]
    return (*saved[:-1], saved[-1]._replace(state=st))


def replay(stack, base, prior, delta, direct, budget):
    norm = delta.flatten(1).norm(dim=-1)
    if budget == "adaptive":
        b = earliest(norm, base.cuts)
        safe = b < 16
    else:
        b = torch.full((len(norm),), budget, dtype=torch.long)
        safe = norm < base.cuts[:, 0]
    tokens = base.tokens.clone()
    final = tuple(
        f._replace(state=torch.empty_like(f.state), tail=torch.empty_like(f.tail))
        for f in prior
    )
    total = success = miss = split = 0
    for k in (*CUTS, 16):
        rows = (b == k).nonzero().flatten()
        if not len(rows):
            continue
        word = torch.full((len(rows),), 3, dtype=torch.long)
        cache, out = advance(stack, n.select(prior, rows), word, k, direct)
        total += k * len(rows)
        match = torch.ones(len(rows), dtype=torch.bool)
        if k:
            partial = torch.stack(out, 1)
            tokens[rows, :k] = partial
            match = (partial == base.tokens[rows, :k]).all(1)
            word = out[-1]
        ok = match & safe[rows]
        success += int(ok.sum())
        split += int((~match).sum())
        miss += int((match & ~safe[rows]).sum())
        if bool(ok.any()):
            write_cache(final, rows[ok], endpoint(base, rows[ok], delta))
        if bool((~ok).any()):
            fallback = (~ok).nonzero().flatten()
            remaining = rows[fallback]
            cache, out = advance(
                stack, n.select(cache, fallback), word[fallback], 16 - k, direct
            )
            total += (16 - k) * len(remaining)
            if k < 16:
                tokens[remaining, k:] = torch.stack(out, 1)
            write_cache(final, remaining, cache)
    if success + miss + split != len(norm):
        raise ArithmeticError("incomplete branch coverage")
    return (
        tokens,
        final,
        {
            "success": success,
            "generated": total,
            "prefix_changed": split,
            "unchanged_prefix_rejected": miss,
        },
    )


def compare(x, y):
    if not torch.equal(x[0], y[0]):
        raise ArithmeticError("token divergence")
    peak = max(
        z.error(a, b)
        for left, right in zip(x[1], y[1], strict=True)
        for a, b in zip(left, right, strict=True)
    )
    if peak > TOL:
        raise ArithmeticError("cache divergence")
    return peak


@torch.no_grad()
def evaluate():
    records = []
    for seed in SEEDS:
        stack = l.t.make(seed)
        ref = {}
        for direct in (False, True):
            saved = prepare(stack, seed, direct)
            for num in (1, 3):
                prior = prefill(stack, seed, num, direct)
                delta = prior[-1].state - saved.start
                threshold = earliest(delta.flatten(1).norm(dim=-1), saved.cuts)
                trials = {}
                for budget in (*CUTS, "adaptive"):
                    base = (
                        saved
                        if budget == "adaptive"
                        else saved._replace(
                            cuts=saved.cuts[
                                :, CUTS.index(budget) : CUTS.index(budget) + 1
                            ].clone()
                        )
                    )
                    trials[str(budget)] = replay(
                        stack, base, prior, delta, direct, budget
                    )
                states, words = advance(
                    stack,
                    prior,
                    torch.full((len(delta),), 3, dtype=torch.long),
                    16,
                    direct,
                )
                truth = (torch.stack(words, 1), states)
                first = l.first(saved.tokens, truth[0])
                if not bool((first[-32:] == 16).all()):
                    raise ArithmeticError("unrelated tool changed")
                if not direct:
                    ref[num] = truth
                methods = {
                    k: {**v[-1], "max_error": compare(v, truth)}
                    for k, v in trials.items()
                }
                records.append(
                    {
                        "seed": seed,
                        "flipped": num,
                        "direct": direct,
                        "first": first.tolist(),
                        "pass_from": threshold.tolist(),
                        "methods": methods,
                        "matrix_direct_error": compare(ref[num], truth),
                    }
                )
    return {"tol": TOL, "cuts": CUTS, "cases": records}


if __name__ == "__main__":
    l.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, allow_nan=False, separators=(",", ":"))
    )
