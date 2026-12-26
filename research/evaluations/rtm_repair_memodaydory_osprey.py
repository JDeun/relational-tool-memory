"""OSPREY. Recycle a query-aligned matrix write, preserving downstream caches."""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_ash as ash
import rtm_repair_memodaydory_cypress as cy
import torch
from torch.nn.functional import pad

g, DT = ash.g, ash.DT
SEEDS = (1753101, 1753102, 1753103)
TOKENS = (4, 5, 6)
SITES = (0, 2, 4)
TOL = 1e-9
GRAD_TOL = 1e-8


class State(NamedTuple):
    caches: tuple
    edited: torch.Tensor | None
    query: torch.Tensor | None
    vector: torch.Tensor | None
    site: int


def initial(stack, n):
    return State(ash.initial(stack, n), None, None, torch.zeros(n, 6, dtype=DT), -1)


def recover(state):
    if state.vector is not None:
        return state.vector
    base = state.caches[SITES.index(state.site)].state
    diff = state.edited - base
    return (state.query[:, :3, :, None] * diff[:, :3]).sum(-2).flatten(1)


def step(stack, state, site, tokens, write, direct=False):
    """Only the chosen site's edit expires. Each higher site keeps its full update."""
    if site not in (-1, *SITES) or write.shape != (len(tokens), 6) or write.dtype != DT:
        raise ValueError("expected site -1,0,2,4 and FP64 writes [N,6]")
    x = stack.ctx.net.w["model.embed_tokens.weight"][tokens]
    counts = Counter()
    caches = []
    edited = query = None
    vector = write if direct or site == -1 else None
    for h, net, prev in zip(SITES, stack.nets, state.caches, strict=True):
        saved, u, r = g.project(net, prev, x, counts)
        caches.append(saved)
        source, delta = saved.state, None
        if h == site:
            if direct:
                delta = pad(write, (0, 2)).reshape(-1, 4, 2)
            else:
                query = g.s.unit(r).repeat_interleave(2, 1) / math.sqrt(r.shape[-1])
                edited = source = saved.state + cy.patch(query, write)
        x = g.emit(net, h, x, u, r, source, counts, delta)
    return x, State(tuple(caches), edited, query, vector, site)


def trace(stack, site, writes, direct=False):
    state = initial(stack, writes.size(1))
    outputs, values, caches = [], [], []
    for token, write in zip(TOKENS, writes, strict=True):
        x, state = step(
            stack, state, site, torch.full((len(write),), token), write, direct
        )
        outputs.append(x)
        values.append(recover(state))
        caches.append(torch.cat([v.flatten(1) for c in state.caches for v in c], 1))
    return tuple(torch.stack(t) for t in (outputs, values, caches))


def errors(left, right):
    return (left.detach() - right.detach()).abs().amax((1, 2)).tolist()


def audit(seed):
    stack = ash.t.make(seed)
    n = 32
    rng = torch.Generator().manual_seed(seed * 10 + 5)
    every = torch.randn(3, n, 6, dtype=DT, generator=rng)
    first = every.clone()
    first[1:] = 0
    clean = trace(stack, -1, torch.zeros_like(every))
    probes = [torch.randn(t.shape, dtype=DT, generator=rng) for t in clean]
    cases = []
    for site in SITES:
        for schedule, writes in (("first", first), ("every", every)):
            # One fixed vector-Jacobian product through all three steps.
            w = writes.detach().requires_grad_()
            literal = trace(stack, site, w)
            direct = trace(stack, site, w, True)
            grads = []
            for path in (literal, direct):
                loss = sum((v * p).sum() for v, p in zip(path, probes, strict=True))
                grads.append(torch.autograd.grad(loss, w)[0])
            output, read, common = [
                errors(a, b) for a, b in zip(literal, direct, strict=True)
            ]
            grad = errors(*grads)
            if not all(v <= TOL for v in output + read + common) or not all(
                v <= GRAD_TOL for v in grad
            ):
                raise ArithmeticError("literal and compressed paths diverged")
            cases.append(
                {
                    "site": site,
                    "schedule": schedule,
                    "output_error": output,
                    "recovery_error": read,
                    "cache_error": common,
                    "gradient_error": grad,
                    "output_vs_clean": errors(literal[0], clean[0]),
                    "cache_vs_clean": errors(literal[2], clean[2]),
                }
            )
    return {"seed": seed, "rows": n, "cases": cases}


if __name__ == "__main__":
    ash.t.setup()
    result = {
        "study": "OSPREY",
        "tokens": TOKENS,
        "tol": TOL,
        "gradient_tol": GRAD_TOL,
        "runs": [audit(seed) for seed in SEEDS],
    }
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
