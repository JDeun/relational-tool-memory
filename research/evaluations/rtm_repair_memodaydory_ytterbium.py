"""YTTERBIUM. Store four scalars per history and invalidate token-dependent effects."""

import json
from collections import Counter

import rtm_repair_memodaydory_titanium as t
import torch

g = t.g
SEEDS = (1725101, 1725102, 1725103)


def factors(x):
    a, b, w = x.unbind(1)
    return torch.stack((a * w, b * w, a * b, w), 1)


def correct(x, coeff):
    x[:, 0].neg_()
    coeff[:, 0] = x[:, 0] * x[:, 2]
    coeff[:, 2] = x[:, 0] * x[:, 1]


def words(stack, start):
    return stack.nets[0].w["model.embed_tokens.weight"][start : start + 4]


def suffix(stack, x):
    for j in (1, 2):
        net = stack.nets[j]
        prev = t.expand(stack.prev[j], len(x))
        saved, u, r = g.project(net, prev, x, Counter())
        x = g.emit(net, 2 * j, x, u, r, saved.state, Counter())
    return x


def literal(stack, start, matrices):
    net = stack.nets[0]
    state = (stack.prev[0].state + matrices).flatten(0, 1)
    prior = t.expand(stack.prev[0], len(state))._replace(state=state)
    x = words(stack, start).repeat(len(matrices), 1)
    saved, u, r = g.project(net, prior, x, Counter())
    return suffix(stack, g.emit(net, 0, x, u, r, saved.state, Counter()))


def prepare(stack, start):
    ctx = stack.ctx._replace(second=stack.nets[0], previous=t.expand(stack.prev[0], 4))
    return g.q.resolve(ctx, words(stack, start))


def project(mem, basis):
    return (mem.direction[..., None] * basis).sum(-2)


def compact(stack, mem, coeff, effect):
    raw = mem.offset + (mem.direction[..., None] * stack.prev[0].state).sum(-2)
    joint = raw + coeff[:, :, None, None] * effect
    n = len(coeff)
    x = g.post(
        stack.nets[0],
        0,
        mem.slot.repeat(n, 1),
        mem.gate.repeat(n, 1),
        joint.flatten(0, 1),
        Counter(),
    )
    return suffix(stack, x)


def check(x, y):
    d = float((x - y).abs().max())
    if not d <= t.TOL or not torch.equal(x >= 0, y >= 0):
        raise ArithmeticError("read mismatch")
    return d


@torch.no_grad()
def trial(seed):
    stack = t.make(seed)
    rng = torch.Generator().manual_seed(seed * 100 + 47)
    x = 2 * torch.rand(128, 3, generator=rng, dtype=t.DT) - 1
    basis = 0.125 * torch.randn(4, 4, 3, 2, generator=rng, dtype=t.DT)
    coeff = factors(x)
    original = coeff.clone()
    cache = {s: project(prepare(stack, s), basis) for s in (4, 8)}
    records = []
    history = {}
    for j, label in enumerate(("base", "edit", "undo", "redo")):
        if j:
            correct(x, coeff)
        if not torch.equal(coeff, factors(x)) or not torch.equal(
            coeff[:, [1, 3]], original[:, [1, 3]]
        ):
            raise ArithmeticError("unrelated write changed")
        full = coeff[:, :, None, None, None] * basis
        for start in (4, 8):
            ref = literal(stack, start, full)
            mem = prepare(stack, start)
            dynamic = compact(stack, mem, coeff, project(mem, basis))
            compiled = compact(stack, mem, coeff, cache[start])
            stale = compact(stack, mem, coeff, cache[4])
            if j < 2:
                history[start, j] = ref
            change = (ref - history[start, 0]).abs().amax(1) > t.TOL
            gap = (stale - ref).abs().amax(1)
            if start == 4 and bool((gap > t.TOL).any()):
                raise ArithmeticError("matched projection")
            records.append(
                {
                    "stage": label,
                    "tokens": start,
                    "rows": len(ref),
                    "dynamic": check(ref, dynamic),
                    "compiled": check(ref, compiled),
                    "restore": check(ref, history[start, j % 2]),
                    "changed": change.reshape(-1, 4).sum(0).tolist(),
                    "stale": int((gap > t.TOL).sum()),
                    "stale_sign": int(((ref >= 0) != (stale >= 0)).any(1).sum()),
                    "stale_max": float(gap.max()),
                }
            )
    return {
        "seed": seed,
        "cases": records,
        "storage": {
            "basis": basis.numel(),
            "full": full.numel(),
            "scalar": coeff.numel(),
            "projection_per_set": cache[4].numel(),
            "histories": len(x),
        },
        "products": {
            "full_init_after_factors": 96,
            "full_edit_after_factors": 48,
            "scalar_init": 3,
            "scalar_edit": 2,
            "compile_per_set": 96,
            "dynamic_per_read": 32,
            "compiled_per_read": 8,
        },
    }


if __name__ == "__main__":
    t.setup()
    print(json.dumps([trial(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
