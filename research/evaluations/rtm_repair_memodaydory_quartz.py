"""QUARTZ. Condition a second recurrent read on a change to an earlier one."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_ruchbah as r
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_galleon import cache
from rtm_repair_memodaydory_ruchbah import g, u

SEEDS = (1682101, 1682102, 1682103)


class Context(NamedTuple):
    net: object
    mem: object
    second: object
    previous: object
    prefix: torch.Tensor


def context(seed, size):
    net = g.network(seed)
    x = torch.zeros((size, 8), dtype=u.DT)
    mem = g.memory(net, x)
    basis = net.w["model.embed_tokens.weight"]
    prefix = torch.stack(
        [basis[1].expand(size, 8), basis[2].expand(size, 8), basis[3] + 0.2 * mem.mean],
        1,
    )
    h = net.layer(net.layer(prefix, 0), 1)
    # Reuse the same recurrence with layers 2 and 3 substituted for 0 and 1.
    weights = {
        k.replace("model.layers.2.", "model.layers.0.").replace(
            "model.layers.3.", "model.layers.1."
        ): v
        for k, v in net.w.items()
        if k.startswith(("model.layers.2.", "model.layers.3."))
    }
    second = g.Dory(net.c, weights, g.recurrent)
    return Context(net, mem, second, cache.prepare(second, h), prefix)


def resolve(ctx, slot):
    net, previous = ctx.second, ctx.previous
    proj, packed, decay, beta = cache._project(net, slot)
    windows = torch.cat((previous.tail, packed[:, None]), 1).transpose(1, 2)
    v, k, q = cache._parts(net, windows)
    n, m, h, f = v.shape
    gates = beta.reshape(n, m, h, 1)
    query = g.unit(q).repeat_interleave(h // q.size(1), dim=1) / math.sqrt(q.size(-1))
    offset = v.new_zeros(n, h, f)
    for j in reversed(range(m)):
        factor = (query * k[:, j]).sum(-1, keepdim=True) * gates[:, j]
        offset = offset + factor * v[:, j]
        query = query - k[:, j] * factor
    direction = query * decay.exp()[..., None]
    gate = F.silu(net.linear(cache._MIX + "z_proj", proj))
    return ctx.mem._replace(
        slot=slot, previous=previous, direction=direction, offset=offset, gate=gate
    )


def reduced(net, mem, state):
    return g.end(net, mem, mem.offset + (state * mem.direction[..., None]).sum(-2))


def literal(net, previous, slot, state):
    h = cache.finish(net, cache.Cache(previous.tail, state), slot)
    return net.layer(h[:, None], 1)[:, 0]


def read(ctx, early, late, full=False):
    if full:
        h = literal(ctx.net, ctx.mem.previous, ctx.mem.slot, early)
        return literal(ctx.second, ctx.previous, h, late)
    h = reduced(ctx.net, ctx.mem, early)
    return reduced(ctx.second, resolve(ctx, h), late)


def writes(ctx, x, t):
    first, last = r.update(x, t)
    early = ctx.mem.previous.state
    late = ctx.previous.state
    return torch.cat((early[:, :3] + first, early[:, 3:]), 1), torch.cat(
        (late[:, :3], late[:, 3:] + last), 1
    )


def error(x, y):
    err = float((x - y).abs().max())
    if not err <= 1e-10:
        raise ArithmeticError("non-equivalent reads")
    return err


def trial(seed):
    ctx = context(seed, 80)
    ids = torch.arange(40)
    x = torch.cat([r.inputs(ids, p) for p in (0, 1)])
    t = (
        torch.randn(55, dtype=u.DT, generator=torch.Generator().manual_seed(seed + 410))
        * 0.2
    )
    early, late = writes(ctx, x, t)
    seq = torch.cat([ctx.prefix, ctx.mem.slot[:, None]], 1)
    for j in range(4):
        seq = ctx.net.layer(seq, j)
    return {
        "seed": seed,
        "rows": len(x),
        "plain": error(
            seq[:, -1], read(ctx, ctx.mem.previous.state, ctx.previous.state)
        ),
        "early": error(
            read(ctx, early, ctx.previous.state),
            read(ctx, early, ctx.previous.state, True),
        ),
        "both": error(read(ctx, early, late), read(ctx, early, late, True)),
        "changed": int(
            (read(ctx, early, late) != read(ctx, early, ctx.previous.state))
            .any(1)
            .sum()
        ),
    }


if __name__ == "__main__":
    u.setup()
    print(json.dumps([trial(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
