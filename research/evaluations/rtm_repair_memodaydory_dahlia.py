"""DAHLIA. Continuous contexts from the first causal Dory query after a mixed input."""

import json
from collections import Counter

import rtm_repair_memodaydory_ash as a
import torch

SEEDS = tuple(range(1791201, 1791205))
BATCH = 128
DT = a.DT
setup = a.t.setup


def inputs(seed, n, vocab):
    """Choose two distinct embedding rows uniformly, using a separate input RNG."""
    if n < 1 or vocab < 2:
        raise ValueError("need a positive batch and at least two distinct tokens")
    rng = torch.Generator().manual_seed(seed)
    prefix = torch.randint(vocab, (n, 6), generator=rng)
    left = torch.randint(vocab, (n,), generator=rng)
    right = (left + torch.randint(1, vocab, (n,), generator=rng)) % vocab
    alpha = torch.rand(n, dtype=DT, generator=rng).clamp_min(torch.finfo(DT).eps)
    return prefix, left, right, alpha


def mix(words, left, right, alpha):
    weight = alpha[:, None]
    return weight * words[left] + (1 - weight) * words[right]


def direction(r):
    """Read the first query head before the normal Dory query normalization."""
    if r.ndim != 3 or r.size(1) == 0 or r.size(2) != 3 or r.dtype != torch.float64:
        raise ValueError("expected FP64 [batch, query heads, 3]")
    q = r[:, 0]
    length = q.abs().sum(-1, keepdim=True)
    if not torch.isfinite(length).all() or (length == 0).any():
        raise ArithmeticError("undefined context direction")
    return q / length


def advance(stack, caches, x):
    taps, updated = [], []
    count = Counter()
    for h, layer, prev in zip(a.t.SITES, stack.nets, caches, strict=True):
        saved, u, r = a.g.project(layer, prev, x, count)
        taps.append((x, u, r, saved.state))
        updated.append(saved)
        x = a.g.emit(layer, h, x, u, r, saved.state, count)
    return taps, x, tuple(updated)


@torch.no_grad()
def prepare(seed):
    if seed not in SEEDS:
        raise ValueError("unknown network seed")
    stack = a.t.make(seed)
    words = stack.ctx.net.w["model.embed_tokens.weight"]
    prefix, left, right, alpha = inputs(seed + 100, BATCH, len(words))
    caches = a.initial(stack, BATCH)
    for ids in prefix.T:
        _, _, caches = advance(stack, caches, words[ids])
    taps, last_hidden, caches = advance(stack, caches, mix(words, left, right, alpha))
    contexts = direction(taps[0][2])
    return stack, contexts, taps, last_hidden, caches


def evaluate():
    records, contexts = [], []
    for seed in SEEDS:
        stack, features, _, _, _ = prepare(seed)
        contexts.extend(features.tolist())
        words = stack.ctx.net.w["model.embed_tokens.weight"]
        raw = inputs(seed + 100, BATCH, len(words))
        for prefix, left, right, alpha in zip(*(v.tolist() for v in raw), strict=True):
            records.append(
                {
                    "seed": seed,
                    "input_seed": seed + 100,
                    "prefix": prefix,
                    "left": left,
                    "right": right,
                    "alpha": alpha,
                }
            )
    return {
        "inputs": records,
        "contexts": contexts,
        "mix": "alpha * left + (1 - alpha) * right",
    }


if __name__ == "__main__":
    setup()
    print(
        json.dumps(evaluate(), allow_nan=False, sort_keys=True, separators=(",", ":"))
    )
