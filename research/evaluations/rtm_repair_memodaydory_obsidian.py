"""OBSIDIAN. Split the last recurrent read from the cache for fixed continuations."""

import json
import math

import rtm_repair_memodaydory_flint as f
import rtm_repair_memodaydory_marble as m
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_slate import TOL, advance, cache, unit

SEEDS = (1691101, 1691102, 1691103)
TOKENS = (4, 5, 6, 4)
MODES = ("clean", "temporary", "direct", "persist")


def last_layer(net):
    weights = {
        key.replace("model.layers.4.", "model.layers.0."): value
        for key, value in net.w.items()
        if key.startswith("model.layers.4.")
    }
    return f.g.Dory(net.c, weights, f.g.recurrent)


def read(state, query, effect, mode):
    """Return raw read and saved matrix, never modifying the caller's state."""
    scale = math.sqrt(query.size(-1))
    source = state
    if mode in ("temporary", "persist"):
        norm2 = query.square().sum(-1, keepdim=True)
        # Dory's normalization includes epsilon, so norm2 need not be one.
        if not bool((norm2 > 0).all()):
            raise ArithmeticError("zero or invalid query direction")
        axis = scale * query / norm2
        source = state + axis[..., None] * effect.unsqueeze(-2)
    elif mode not in ("clean", "direct"):
        raise ValueError("unknown read")
    raw = (source * query[..., None]).sum(-2) / scale
    if mode == "direct":
        raw = raw + effect
    return raw, source if mode == "persist" else state


def finish(net, previous, x, effect, mode):
    u, packed, decay, beta = cache._project(net, x)
    window = torch.cat((previous.tail, packed[:, None]), 1)
    v, k, q = cache._parts(net, window.transpose(1, 2))
    state = advance(previous.state, decay, beta, k, v)
    query = unit(q).repeat_interleave(state.size(1) // q.size(1), dim=1)
    raw, saved = read(state, query, effect, mode)
    gate = F.silu(net.linear(cache._MIX + "z_proj", u))
    grouped = net.norm((raw.flatten(1) * gate).reshape(len(x), q.size(1), -1))
    h4 = x + net.linear(
        cache._MIX + "out_proj", grouped.flatten(1) * net.w[cache._MIX + "norm.weight"]
    )
    return cache.Cache(window[:, 1:].clone(), saved), h4


def reference(ctx, last, seq):
    """Independent full-sequence forward and triangular reconstruction of caches."""
    memories = []
    for layer, net in zip((0, 2, 4), (ctx.net, ctx.second, last), strict=True):
        memories.append(cache.prepare(net, seq))
        seq = ctx.net.layer(seq, layer)
        if layer < 4:
            seq = ctx.net.layer(seq, layer + 1)
    return tuple(memories), seq[:, -1]


def step(ctx, last, memories, word, effect, mode):
    early, middle, final = memories
    lower = m.advance(ctx, early, middle, word)
    saved, h4 = finish(last, final, lower.h3, effect, mode)
    return (lower.early, lower.late, saved), h4


def compare(left, right):
    saved, h4 = left
    ref, base = right
    out = {"h4": m.diff(h4, base)}
    for layer, a, b in zip((0, 2, 4), saved, ref, strict=True):
        out[f"state{layer}"] = m.diff(a.state, b.state)
        out[f"tail{layer}"] = m.diff(a.tail, b.tail)
    return out


@torch.no_grad()
def audit(seed):
    x = f.j.features(torch.arange(80))
    ctx = f.j.q.context(seed, len(x))
    last = last_layer(ctx.net)
    t = 0.025 * torch.randn(
        22, dtype=f.u.DT, generator=torch.Generator().manual_seed(seed * 100 + 7)
    )
    effect = f.effects(x, t)
    seq = ctx.prefix
    initial = reference(ctx, last, seq)
    paths = dict.fromkeys(MODES, initial)
    records = []
    for i, token in enumerate(TOKENS):
        word = ctx.net.w["model.embed_tokens.weight"][token].expand(len(x), -1)
        seq = torch.cat((seq, word[:, None]), 1)
        for key, (memories, _) in paths.items():
            paths[key] = step(
                ctx, last, memories, word, effect, key if i == 0 else "clean"
            )
        check = compare(paths["clean"], reference(ctx, last, seq))
        if any(v["rows"] for v in check.values()):
            raise ArithmeticError("normal streaming and full reference disagree")
        records.append(
            {
                "token": token,
                "reference": check,
                "vs_direct": compare(paths["temporary"], paths["direct"]),
                **{key: compare(paths[key], paths["clean"]) for key in MODES[1:]},
            }
        )
    return {"seed": seed, "rows": len(x), "tol": TOL, "tokens": records}


if __name__ == "__main__":
    f.u.setup()
    print(json.dumps([audit(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
