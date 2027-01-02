"""CYPRESS. Persistent minimum-norm writes into layer four after its innovations."""

import json
import math
from collections import Counter

import rtm_repair_memodaydory_ash as ash
import torch

t, g, DT = ash.t, ash.g, ash.DT
SEEDS = (1745201, 1745202, 1745203)
TOKENS = (4, 5, 8)
TOL = 1e-9


def patch(query, write):
    """The minimum Frobenius norm solution of q.T @ M = w on active heads."""
    axis = query[:, :3]
    norm = axis.square().sum(-1, keepdim=True)
    if not (norm > 0).all():
        raise ArithmeticError("zero query")
    active = (axis / norm)[..., None] * write.reshape(-1, 3, 1, 2)
    return torch.nn.functional.pad(active, (0, 0, 0, 0, 0, 1))


def step(stack, caches, tokens, write, direct=False, carry=0.25):
    if write.shape != (len(tokens), 6):
        raise ValueError("expected [N,6] writes")
    clean, dirty = caches
    x = stack.ctx.net.w["model.embed_tokens.weight"][tokens]
    common = []
    counts = Counter()
    for i, h in enumerate((0, 2)):
        net = stack.nets[i]
        saved, u, q = g.project(net, clean[i], x, counts)
        x = g.emit(net, h, x, u, q, saved.state, counts)
        common.append(saved)
    net = stack.nets[-1]
    prev = clean[-1]
    _, packed, decay, beta = g.cache._project(net, x)
    window = torch.cat((prev.tail, packed[:, None]), 1)
    value, key, q = g.cache._parts(net, window.transpose(1, 2))
    query = g.s.unit(q).repeat_interleave(2, dim=1) / math.sqrt(q.shape[-1])
    base = g.s.advance(prev.state, decay, beta, key, value)
    old = carry * (dirty[-1].state - prev.state)
    add = patch(query, write)
    if direct:
        # Subtract the two affine recurrences. Only the homogeneous part remains.
        diff = g.s.advance(old, decay, beta, key, torch.zeros_like(value)) + add
        edited = base + diff
    else:
        edited = g.s.advance(prev.state + old, decay, beta, key, value) + add
        diff = edited - base
    read = (query[..., None] * diff).sum(-2).flatten(1)
    c = g.cache.Cache(window[:, 1:].clone(), base)
    return read, ((*common, c), (*common, c._replace(state=edited)))


def trace(stack, writes, direct=False, carry=0.25):
    initial = ash.initial(stack, len(writes[0]))
    caches = (initial, initial)
    out = []
    states = []
    for token, w in zip(TOKENS, writes, strict=True):
        h, caches = step(stack, caches, torch.full((len(w),), token), w, direct, carry)
        out.append(h)
        states.append(
            torch.cat([v.flatten(1) for path in caches for c in path for v in c], 1)
        )
    return torch.stack(out, 1), torch.stack(states, 1)


def errors(a, b):
    return (a - b).abs().amax((0, 2)).tolist()


@torch.no_grad()
def audit(seed):
    stack = t.make(seed)
    n = 32
    rng = torch.Generator().manual_seed(seed * 10 + 5)
    write = torch.randn(3, n, 6, generator=rng, dtype=DT)
    first = write.clone()
    first[1:] = 0
    rows = []
    for schedule, w in (("first", first), ("every", write), ("erased", write * 0)):
        h, state = trace(stack, w)
        other, dstate = trace(stack, w, True)
        local, _ = trace(stack, w, carry=0)
        expected = torch.nn.functional.pad(w.transpose(0, 1), (0, 2))
        out = errors(h, other)
        stored = errors(state, dstate)
        reset = errors(local, expected)
        blank = errors(h, torch.zeros_like(h))
        if (
            not all(x <= TOL for x in out + stored + reset)
            or not (h[:, :, 6:] == 0).all()
        ):
            raise ArithmeticError("matrix and difference paths diverged")
        if schedule == "erased" and max(blank) > TOL:
            raise ArithmeticError("zero write was not neutral")
        rows.append(
            {
                "schedule": schedule,
                "output_error": out,
                "state_error": stored,
                "reset_error": reset,
                "abs_output": blank,
                "carry_changed": ((h - local).abs().amax(-1) > TOL).sum(0).tolist(),
            }
        )
    return {"seed": seed, "tokens": TOKENS, "n": n, "cases": rows}


if __name__ == "__main__":
    t.setup()
    print(json.dumps([audit(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
