"""SPRUCE. Compare a persistent write with its causal expansion in raw reads."""

import json
from collections import Counter

import rtm_repair_memodaydory_ash as a
import torch

g = a.g
DT = a.DT
SITES = a.t.SITES
SEEDS = range(1774101, 1774105)
PATHS = ((5, 6, 7), (5, 7, 6))
TOL = 1e-8


def _read(state, r):
    query = g.s.unit(r).repeat_interleave(state.size(1) // r.size(1), 1)
    return g.o.read(state, query, None, "clean")[0]


def base(stack, site):
    """Return the clean matrix and its raw read operator using only tokens through 5."""
    if site not in SITES:
        raise ValueError("invalid site")
    net = stack.ctx.net
    words = net.w["model.embed_tokens.weight"]
    seq = torch.cat((stack.ctx.prefix, words[None, 4:6]), 1)
    for h in range(site):
        seq = net.layer(seq, h)
    layer = stack.nets[SITES.index(site)]
    clean = g.cache.prepare(layer, seq).state
    _, packed, _, _ = g.cache._project(layer, seq)
    width = layer.c["linear_conv_kernel_dim"]
    _, _, r = g.cache._parts(layer, packed[:, -width:].transpose(1, 2))
    units = torch.eye(24, dtype=DT).reshape(24, 4, 3, 2)
    return clean.flatten(1), _read(units, r).flatten(1).T.contiguous()


def _advance_pair(net, prev, x, delta):
    """Advance both matrices with shared decay, keys and gates. Values cancel in delta."""
    u, packed, decay, beta = g.cache._project(net, x)
    window = torch.cat((prev.tail, packed[:, None]), 1)
    v, key, r = g.cache._parts(net, window.transpose(1, 2))
    state = g.s.advance(prev.state, decay, beta, key, v)
    delta = g.s.advance(delta, decay, beta, key, torch.zeros_like(v))
    return g.cache.Cache(window[:, 1:].clone(), state), u, r, delta


def trace(stack, site, tokens, change, direct=False):
    """Read teacher-forced tokens after 4. Write only on the first step at 5."""
    if (
        site not in SITES
        or tokens.ndim != 2
        or tokens.dtype != torch.long
        or not tokens.numel()
        or (tokens[:, 0] != 5).any()
        or ((tokens < 0) | (tokens >= 32)).any()
        or change.shape != (len(tokens), 24)
        or change.dtype != DT
        or not torch.isfinite(change).all()
    ):
        raise ValueError(
            "expected site 0/2/4, token rows starting at 5 and FP64 changes"
        )
    n = len(tokens)
    net = stack.ctx.net
    words = net.w["model.embed_tokens.weight"]
    caches = a.initial(stack, n)
    delta = change.reshape(n, 4, 3, 2)
    count, outputs = Counter(), []
    for i, ids in enumerate((tokens.new_full((n,), 4), *tokens.T), start=-1):
        x = words[ids]
        updated = []
        for h, layer, prev in zip(SITES, stack.nets, caches, strict=True):
            inject = direct and h == site and i >= 0
            if inject and i > 0:
                saved, u, r, delta = _advance_pair(layer, prev, x, delta)
            else:
                saved, u, r = g.project(layer, prev, x, count)
            if h == site and i == 0:
                # The direct path returns this sum for verification only.
                state5 = (saved.state + delta).flatten(1)
                if not direct:
                    saved = saved._replace(state=state5.reshape_as(saved.state))
            effect = _read(delta, r) if inject else None
            x = g.emit(layer, h, x, u, r, saved.state, count, effect)
            updated.append(saved)
        caches = tuple(updated)
        if i >= 0:
            outputs.append(x)
    return state5, net.norm(torch.stack(outputs, 1)) @ words.T


def reference(stack, tokens):
    """Independent clean forward from the full prefix, without incremental caches."""
    net = stack.ctx.net
    words = net.w["model.embed_tokens.weight"]
    ids = torch.cat((tokens.new_full((len(tokens), 1), 4), tokens), 1)
    x = torch.cat((stack.ctx.prefix.expand(len(tokens), -1, -1), words[ids]), 1)
    for h in range(5):
        x = net.layer(x, h)
    return net.norm(x[:, -tokens.size(1) :]) @ words.T


def compare(x, y):
    err = (x - y).abs().amax((0, 2))
    flips = (x.argmax(-1) != y.argmax(-1)).sum(0)
    if not (err <= TOL).all() or flips.any():
        raise ArithmeticError("logit or token mismatch")
    return {"max_abs": err.tolist(), "flips": flips.tolist()}


@torch.no_grad()
def audit(seed):
    stack = a.t.make(seed)
    rng = torch.Generator().manual_seed(seed * 100 + 13)
    change = 0.125 * torch.randn(32, 24, dtype=DT, generator=rng)
    rows = []
    for path in PATHS:
        tokens = torch.tensor(path).expand(len(change), -1)
        clean = reference(stack, tokens)
        for site in SITES:
            initial, _ = base(stack, site)
            for label, delta in (("off", torch.zeros_like(change)), ("on", change)):
                saved, literal = trace(stack, site, tokens, delta)
                check, direct = trace(stack, site, tokens, delta, True)
                err = (torch.stack((saved, check)) - (initial + delta)).abs().max()
                if not err <= TOL:
                    raise ArithmeticError("incorrect token 5 state")
                row = {
                    "site": site,
                    "tokens": path,
                    "write": label,
                    "state_max_abs": float(err),
                    "direct": compare(literal, direct),
                }
                if label == "off":
                    row["reference"] = compare(literal, clean)
                    row["direct_reference"] = compare(direct, clean)
                rows.append(row)
    return {"seed": seed, "rows": len(change), "tol": TOL, "cases": rows}


if __name__ == "__main__":
    a.t.setup()
    print(json.dumps([audit(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
