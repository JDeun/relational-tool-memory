"""TITANIUM. Update the prefix once, then ask four separate token questions."""

import json
from collections import Counter

import rtm_repair_memodaydory_lithium as l
import torch

g = l.g
DT = l.DT
setup = g.f.u.setup
SEEDS = (1721101, 1721102, 1721103)
TOKENS = (4, 5, 6, 7)
SITES = (0, 2, 4)
TOL = 1e-10


def make(seed):
    return g.prepare(seed, 1)


def expand(cache, n):
    return g.cache.Cache(*(t.expand(n, *t.shape[1:]) for t in cache))


def literal(stack, delta, site):
    count = Counter()
    n = len(delta)
    # Form one state per history before the new words are collected.
    state = stack.prev[SITES.index(site)].state + delta
    x = stack.ctx.net.w["model.embed_tokens.weight"][list(TOKENS)].repeat(n, 1)
    for h, net, prev in zip(SITES, stack.nets, stack.prev, strict=True):
        prior = expand(prev, len(x))
        if h == site:
            prior = prior._replace(state=state.repeat_interleave(len(TOKENS), dim=0))
        saved, u, r = g.project(net, prior, x, count)
        x = g.emit(net, h, x, u, r, saved.state, count)
    return x.reshape(n, len(TOKENS), 8)


def contracted(stack, delta, site):
    # Through the input to the written layer all histories see the same four
    # tokens. Reverse the innovations of each actual question separately.
    x = stack.ctx.net.w["model.embed_tokens.weight"][list(TOKENS)]
    count = Counter()
    for h, net, prev in zip(SITES, stack.nets, stack.prev, strict=True):
        ctx = stack.ctx._replace(second=net, previous=expand(prev, len(x)))
        mem = g.q.resolve(ctx, x)
        raw = mem.offset + (mem.direction[..., None] * prev.state).sum(-2)
        gate = mem.gate
        if h == site:
            effect = (delta[:, None] * mem.direction[None, ..., None]).sum(-2)
            raw = (raw[None] + effect).flatten(0, 1)
            x = x.repeat(len(delta), 1)
            gate = gate.repeat(len(delta), 1)
        x = g.post(net, h, x, gate, raw, count)
    return x.reshape(len(delta), len(TOKENS), 8)


def read(stack, delta, site, direct=False):
    if (
        site not in SITES
        or delta.ndim != 4
        or delta.shape[1:] != (4, 3, 2)
        or not len(delta)
        or delta.dtype != DT
    ):
        raise ValueError("expected nonempty FP64 memory [N,4,3,2] and site 0, 2, or 4")
    return (contracted if direct else literal)(stack, delta, site)


def baseline(stack):
    words = stack.ctx.net.w["model.embed_tokens.weight"][list(TOKENS)]
    seq = torch.cat((stack.ctx.prefix.expand(len(words), -1, -1), words[:, None]), 1)
    for h in range(5):
        seq = stack.ctx.net.layer(seq, h)
    return seq[:, -1]


@torch.no_grad()
def audit(seed):
    stack = make(seed)
    plain = baseline(stack)
    rng = torch.Generator().manual_seed(seed * 100 + 13)
    delta = 0.125 * torch.randn(32, 4, 3, 2, dtype=DT, generator=rng)
    records = []
    for site in SITES:
        for label, v in (("off", torch.zeros_like(delta)), ("on", delta)):
            physical = read(stack, v, site)
            direct = read(stack, v, site, True)
            err = (physical - direct).abs().amax(2)
            deviation = (physical - plain).abs().amax(2)
            if not (err.max() <= TOL and torch.isfinite(deviation).all()):
                raise ArithmeticError("invalid comparison")
            if label == "off" and deviation.max() > TOL:
                raise ArithmeticError("zero write")
            for j, token in enumerate(TOKENS):
                records.append(
                    {
                        "site": site,
                        "write": label,
                        "token": token,
                        "max_abs": float(err[:, j].max()),
                        "changed": int((deviation[:, j] > TOL).sum()),
                        "vs_clean": float(deviation[:, j].max()),
                    }
                )
    return {"seed": seed, "rows": len(delta), "tol": TOL, "cases": records}


if __name__ == "__main__":
    setup()
    print(json.dumps([audit(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
