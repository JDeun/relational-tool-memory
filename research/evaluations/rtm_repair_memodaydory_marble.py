"""MARBLE. Measure which recurrent and convolution memories carry a single write."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_flint as f
import rtm_repair_memodaydory_slate as s
import torch

SEEDS = (1685101, 1685102, 1685103)
TOKENS = (4, 5, 6, 4)
MODES = ("keep", "early", "matrices", "full")


class Trace(NamedTuple):
    early: s.cache.Cache
    late: s.cache.Cache
    h1: torch.Tensor
    h3: torch.Tensor


def advance(ctx, early, late, word):
    early, h1 = s.step(ctx.net, early, word)
    late, h3 = s.step(ctx.second, late, h1)
    return Trace(early, late, h1, h3)


def restore(mode, written, clean):
    """Swap post-token memories only. The current output is already emitted."""
    if mode == "keep":
        return written
    if mode == "early":
        return written._replace(early=clean.early)
    if mode == "matrices":
        return written._replace(
            early=written.early._replace(state=clean.early.state),
            late=written.late._replace(state=clean.late.state),
        )
    if mode == "full":
        return written._replace(early=clean.early, late=clean.late)
    raise ValueError("unknown restoration")


def diff(x, y):
    return s.summarize(s.differences(x, y))


def compare(x, y):
    return {
        "state0": diff(x.early.state, y.early.state),
        "tail0": diff(x.early.tail, y.early.tail),
        "state2": diff(x.late.state, y.late.state),
        "tail2": diff(x.late.tail, y.late.tail),
        "h1": diff(x.h1, y.h1),
        "h3": diff(x.h3, y.h3),
    }


def reference(ctx, sequence):
    """Re-evaluate all four original layers and independently rebuild both caches."""
    h1 = ctx.net.layer(ctx.net.layer(sequence, 0), 1)
    h3 = ctx.net.layer(ctx.net.layer(h1, 2), 3)
    return Trace(
        s.cache.prepare(ctx.net, sequence),
        s.cache.prepare(ctx.second, h1),
        h1[:, -1],
        h3[:, -1],
    )


def verify(state, ref):
    value = max(v["max_abs"] for v in compare(state, ref).values())
    if value > s.TOL:
        raise ArithmeticError("uncorrected reference mismatch")
    return value


@torch.no_grad()
def audit(seed):
    x = f.j.features(torch.arange(80))
    ctx = f.j.q.context(seed, 80)
    t = 0.025 * torch.randn(
        22, dtype=f.u.DT, generator=torch.Generator().manual_seed(seed * 100 + 7)
    )
    base = ctx.mem.previous
    injected = base._replace(state=f.write(ctx, x, t, seed, 0))
    vocab = ctx.net.w["model.embed_tokens.weight"]
    words = [vocab[i].expand(len(x), -1) for i in TOKENS]
    clean = []
    early, late = base, ctx.previous
    seq = ctx.prefix
    errors = []
    for word in words:
        step = advance(ctx, early, late, word)
        clean.append(step)
        early, late = step.early, step.late
        seq = torch.cat((seq, word[:, None]), 1)
        errors.append(verify(step, reference(ctx, seq)))
    target = advance(ctx, injected, ctx.previous, words[0])
    modes = {}
    for mode in MODES:
        initial = advance(ctx, injected, ctx.previous, words[0])
        current = restore(mode, initial, clean[0])
        same = diff(current.h3, target.h3)
        if same["rows"]:
            raise ArithmeticError("changed the emitted result")
        start = compare(current, clean[0])
        later = []
        for word, ref, token in zip(words[1:], clean[1:], TOKENS[1:], strict=True):
            current = advance(ctx, current.early, current.late, word)
            later.append({"token": token, **compare(current, ref)})
        modes[mode] = {
            "target_match": same,
            "first": start,
            "later": later,
            "preserved": all(row["h3"]["rows"] == 0 for row in later),
        }
    return {
        "seed": seed,
        "tol": s.TOL,
        "clean_max": max(errors),
        "target": compare(target, clean[0]),
        "modes": modes,
    }


if __name__ == "__main__":
    f.u.setup()
    print(json.dumps([audit(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
