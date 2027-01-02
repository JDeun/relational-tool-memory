"""IVORY. Read layer two twice, commit clean caches and pull back the last query."""

import json
import math

import rtm_repair_memodaydory_flint as f
import rtm_repair_memodaydory_slate as s
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_slate import cache

SEEDS = (1691101, 1691102, 1691103)
FOLLOW = (5, 6, 4)


def read(state, query):
    return (state * query[..., None]).sum(-2) / math.sqrt(query.size(-1))


def inject(state, query, delta):
    norm2 = query.square().sum(-1, keepdim=True)
    if not bool((norm2 > 0).all()):
        raise ArithmeticError("zero query")
    axis = math.sqrt(query.size(-1)) * query / norm2
    return state + axis[..., None] * delta.unsqueeze(-2)


def literal(delta):
    """Reference backend for layer two, with a temporary write on the final step."""

    def kernel(q, k, v, log_g, beta):
        b, t, m, h, width = v.shape
        n = h // q.size(2)
        query = s.unit(q).repeat_interleave(n, dim=-2)
        keys = s.unit(k).repeat_interleave(n, dim=-2)
        state = v.new_zeros(b, h, q.size(-1), width)
        out = []
        for i in range(t):
            state = state * log_g[:, i].exp()[..., None, None]
            for j in range(m):
                col = keys[:, i, j, ..., None]
                err = v[:, i, j] - (col * state).sum(-2)
                state = state + col * (beta[:, i, j, :, None] * err).unsqueeze(-2)
            if i == t - 1:
                state = inject(state, query[:, i], delta)
            out.append(read(state, query[:, i]))
        return torch.stack(out, dim=1)

    return kernel


def last_layer(net):
    weights = {
        k.replace("model.layers.4.", "model.layers.0."): v
        for k, v in net.w.items()
        if k.startswith("model.layers.4.")
    }
    return f.g.Dory(net.c, weights, f.g.recurrent)


def reference(ctx, last, seq, delta=None):
    """Full causal sequence, optionally propagating the changed layer through four."""
    net = ctx.net
    layer2 = net if delta is None else f.g.Dory(net.c, net.w, literal(delta))
    h1 = net.layer(net.layer(seq, 0), 1)
    h3 = net.layer(layer2.layer(h1, 2), 3)
    h4 = net.layer(h3, 4)
    saved = (
        cache.prepare(net, seq),
        cache.prepare(ctx.second, h1),
        cache.prepare(last, h3),
    )
    return saved, h3[:, -1], h4[:, -1]


def update(net, prev, x):
    proj, packed, decay, beta = cache._project(net, x)
    windows = torch.cat((prev.tail, packed[:, None]), 1)
    value, key, query = cache._parts(net, windows.transpose(1, 2))
    state = s.advance(prev.state, decay, beta, key, value)
    return cache.Cache(windows[:, 1:].clone(), state), proj, query


def finish(net, x, gate, raw):
    groups = net.norm(
        (raw.flatten(1) * gate).reshape(len(x), net.c["linear_num_key_heads"], -1)
    )
    return x + net.linear(
        cache._MIX + "out_proj", groups.flatten(1) * net.w[cache._MIX + "norm.weight"]
    )


def reverse(ctx, last, prev, h3):
    mem = f.j.q.resolve(ctx._replace(second=last, previous=prev), h3)
    raw = mem.offset + (prev.state * mem.direction[..., None]).sum(-2)
    return finish(last, h3, mem.gate, raw)


def split(ctx, last, prev, delta, direct):
    early, h1 = s.step(ctx.net, ctx.mem.previous, ctx.mem.slot)
    middle, proj, q = update(ctx.second, ctx.previous, h1)
    query = s.unit(q).repeat_interleave(middle.state.size(1) // q.size(1), dim=1)
    gate = F.silu(ctx.second.linear(cache._MIX + "z_proj", proj))
    raw = read(middle.state, query)

    def mlp(value):
        h2 = finish(ctx.second, h1, gate, value)
        return ctx.second.layer(h2[:, None], 1)[:, 0]

    # Only the clean input is allowed to advance the final cache.
    clean = mlp(raw)
    late, _, _ = update(last, prev, clean)
    edited = raw + delta if direct else read(inject(middle.state, query, delta), query)
    changed = mlp(edited)
    return (early, middle, late), changed, reverse(ctx, last, prev, changed)


def advance(ctx, last, saved, word):
    early, h1 = s.step(ctx.net, saved[0], word)
    middle, h3 = s.step(ctx.second, saved[1], h1)
    late, proj, q = update(last, saved[2], h3)
    query = s.unit(q).repeat_interleave(late.state.size(1) // q.size(1), dim=1)
    gate = F.silu(last.linear(cache._MIX + "z_proj", proj))
    return (early, middle, late), finish(last, h3, gate, read(late.state, query))


def diff(left, right):
    return s.summarize(s.differences(left, right))


def compare(saved, ref):
    return {
        f"{kind}{idx}": diff(getattr(a, kind), getattr(b, kind))
        for idx, a, b in zip((0, 2, 4), saved, ref, strict=True)
        for kind in ("state", "tail")
    }


@torch.no_grad()
def audit(seed):
    x = f.j.features(torch.arange(80))
    ctx = f.j.q.context(seed, len(x))
    rng = torch.Generator().manual_seed(seed * 100 + 7)
    delta = f.effects(x, 0.025 * torch.randn(22, dtype=f.u.DT, generator=rng))
    last = last_layer(ctx.net)
    prev = reference(ctx, last, ctx.prefix)[0][2]
    seq = torch.cat((ctx.prefix, ctx.mem.slot[:, None]), 1)
    clean, h3, h4 = reference(ctx, last, seq)
    _, target3, target = reference(ctx, last, seq, delta)
    saved, changed, output = split(ctx, last, prev, delta, False)
    direct, _, summed = split(ctx, last, prev, delta, True)
    checks = {
        "literal": diff(output, target),
        "mlp": diff(changed, target3),
        "direct": diff(output, summed),
        **compare(saved, clean),
        **{"direct_" + k: v for k, v in compare(direct, clean).items()},
    }
    # Freezing the mixer at its clean input leaves only the residual difference.
    approx = h4 + (changed - h3)
    later = []
    for token in FOLLOW:
        word = ctx.net.w["model.embed_tokens.weight"][token].expand(len(x), -1)
        seq = torch.cat((seq, word[:, None]), 1)
        saved, reply = advance(ctx, last, saved, word)
        ref, _, expected = reference(ctx, last, seq)
        later.append(
            {"token": token, "h4": diff(reply, expected), **compare(saved, ref)}
        )
    exact = list(checks.values()) + [
        v for row in later for k, v in row.items() if k != "token"
    ]
    return {
        "seed": seed,
        "rows": len(x),
        "tol": s.TOL,
        "changed": diff(output, h4),
        "frozen": diff(approx, target),
        "checks": checks,
        "later": later,
        "max_error": max(v["max_abs"] for v in exact),
        "preserved": all(v["rows"] == 0 for v in exact),
    }


if __name__ == "__main__":
    f.u.setup()
    print(json.dumps([audit(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
