"""PERIDOT. Read an early temporary write through two more lookups without committing it."""

import json
import math

import rtm_repair_memodaydory_flint as f
import rtm_repair_memodaydory_quartz as q
import rtm_repair_memodaydory_slate as s
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_slate import cache

SEEDS = (1691101, 1691102, 1691103)
LATER = (5, 6, 4)


def temporary(state, query, delta):
    norm2 = query.square().sum(-1, keepdim=True)
    if not bool((norm2 > 0).all()):
        raise ArithmeticError("undefined write for zero query")
    direction = math.sqrt(query.shape[-1]) * query / norm2
    return state + direction[..., None] * delta.unsqueeze(-2)


def read(state, query):
    return (state * query[..., None]).sum(-2) / math.sqrt(query.shape[-1])


def forward(net, previous, x):
    u, packed, decay, beta = cache._project(net, x)
    window = torch.cat((previous.tail, packed[:, None]), 1)
    v, k, raw = cache._parts(net, window.transpose(1, 2))
    state = s.advance(previous.state, decay, beta, k, v)
    query = q.g.unit(raw).repeat_interleave(state.size(1) // raw.size(1), 1)
    return cache.Cache(window[:, 1:].clone(), state), query, u


def emit(net, slot, gate, raw):
    grouped = net.norm((raw.flatten(1) * gate).reshape(len(slot), 2, 4))
    return slot + net.linear(
        cache._MIX + "out_proj", grouped.flatten(1) * net.w[cache._MIX + "norm.weight"]
    )


def finish(net, slot, u, raw):
    return emit(net, slot, F.silu(net.linear(cache._MIX + "z_proj", u)), raw)


def mlp(net, x):
    return net.layer(x[:, None], 1)[:, 0]


def reverse(ctx, net, previous, x):
    mem = q.resolve(ctx._replace(second=net, previous=previous), x)
    raw = mem.offset + (previous.state * mem.direction[..., None]).sum(-2)
    return emit(net, x, mem.gate, raw)


def last_layer(net):
    weights = {
        k.replace("model.layers.4.", "model.layers.0."): v
        for k, v in net.w.items()
        if k.startswith("model.layers.4.")
    }
    return q.g.Dory(net.c, weights, q.g.recurrent)


def replay(ctx, last, seq):
    # Full independent clean sequence, including the convolution windows.
    saved = []
    for i, net in enumerate((ctx.net, ctx.second, last)):
        saved.append(cache.prepare(net, seq))
        seq = ctx.net.layer(seq, 2 * i)
        if i != 2:
            seq = ctx.net.layer(seq, 2 * i + 1)
    return saved, seq[:, -1]


def split(ctx, last, prior, word, delta=None, mode="matrix"):
    # Commit only the clean steps. The last one needs no clean output when split.
    early, query, u = forward(ctx.net, prior[0], word)
    raw = read(early.state, query)
    h1 = mlp(ctx.net, finish(ctx.net, word, u, raw))
    middle, q2, u2 = forward(ctx.second, prior[1], h1)
    h2 = finish(ctx.second, h1, u2, read(middle.state, q2))
    h3 = mlp(ctx.second, h2)
    late, q4, u4 = forward(last, prior[2], h3)
    saved = (early, middle, late)
    if delta is None:
        return saved, finish(last, h3, u4, read(late.state, q4))

    changed = (
        raw + delta
        if mode == "direct"
        else read(temporary(early.state, query, delta), query)
    )
    alt1 = mlp(ctx.net, finish(ctx.net, word, u, changed))
    if mode == "literal":
        # Full forward innovations materialize both alternative matrices.
        alt2 = cache.finish(ctx.second, prior[1], alt1)
        return saved, cache.finish(last, prior[2], mlp(ctx.second, alt2))
    if mode == "residual":
        alt2 = h2 + (alt1 - h1)
    elif mode in ("matrix", "direct"):
        alt2 = reverse(ctx, ctx.second, prior[1], alt1)
    else:
        raise ValueError("unknown mode")
    return saved, reverse(ctx, last, prior[2], mlp(ctx.second, alt2))


def diff(x, y):
    return s.summarize(s.differences(x, y))


def compare(actual, reference):
    return {
        f"{key}{i * 2}": diff(getattr(a, key), getattr(b, key))
        for i, (a, b) in enumerate(zip(actual, reference, strict=True))
        for key in ("tail", "state")
    }


@torch.no_grad()
def audit(seed):
    x = f.j.features(torch.arange(80))
    ctx = q.context(seed, len(x))
    last = last_layer(ctx.net)
    t = 0.025 * torch.randn(
        22, dtype=f.u.DT, generator=torch.Generator().manual_seed(seed * 100 + 7)
    )
    delta = f.effects(x, t)
    initial, _ = replay(ctx, last, ctx.prefix)
    seq = torch.cat((ctx.prefix, ctx.mem.slot[:, None]), 1)
    plain, clean = replay(ctx, last, seq)
    saved, answer = split(ctx, last, initial, ctx.mem.slot, delta)
    alternatives = {
        mode: split(ctx, last, initial, ctx.mem.slot, delta, mode)
        for mode in ("literal", "direct", "residual")
    }
    ref = alternatives["literal"][1]
    current = {
        "changed": diff(answer, clean),
        "literal": diff(answer, ref),
        "direct": diff(answer, alternatives["direct"][1]),
        "residual": diff(alternatives["residual"][1], ref),
        "stored": compare(saved, plain),
        "direct_stored": compare(alternatives["direct"][0], plain),
    }
    later = []
    vocab = ctx.net.w["model.embed_tokens.weight"]
    for token in LATER:
        word = vocab[token].expand(len(x), -1)
        seq = torch.cat((seq, word[:, None]), 1)
        plain, clean = replay(ctx, last, seq)
        saved, answer = split(ctx, last, saved, word)
        later.append(
            {"token": token, "h4": diff(answer, clean), "stored": compare(saved, plain)}
        )
    return {
        "seed": seed,
        "tol": s.TOL,
        "rows": len(x),
        "current": current,
        "later": later,
    }


if __name__ == "__main__":
    f.u.setup()
    print(json.dumps([audit(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
