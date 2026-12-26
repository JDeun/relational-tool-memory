"""GRANITE. Count selective read operations while committing only clean caches."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_obsidian as o
import rtm_repair_memodaydory_slate as s
import torch
from torch.nn import functional as F

f = o.f
q = f.j.q
cache = s.cache
SITES = (0, 2, 4)


class Stack(NamedTuple):
    ctx: object
    nets: tuple
    prev: tuple
    word: torch.Tensor


class Result(NamedTuple):
    hidden: torch.Tensor
    stored: tuple
    counts: dict


def prepare(seed, n=80):
    ctx = q.context(seed, n)
    final = o.last_layer(ctx.net)
    prev, _ = o.reference(ctx, final, ctx.prefix)
    return Stack(ctx, (ctx.net, ctx.second, final), prev, ctx.mem.slot)


def project(net, prev, x, count):
    count["project"] += len(x)
    u, p, d, b = cache._project(net, x)
    window = torch.cat((prev.tail, p[:, None]), 1)
    v, k, r = cache._parts(net, window.transpose(1, 2))
    count["advance"] += len(x)
    st = s.advance(prev.state, d, b, k, v)
    return cache.Cache(window[:, 1:].clone(), st), u, r


def post(net, h, x, gate, raw, count):
    count["output"] += len(x)
    z = net.norm(
        (gate * raw.flatten(1)).reshape(len(x), net.c["linear_num_key_heads"], -1)
    )
    out = x + net.linear(
        cache._MIX + "out_proj", z.flatten(1) * net.w[cache._MIX + "norm.weight"]
    )
    if h == 4:
        return out
    count["mlp"] += len(x)
    return net.layer(out[:, None], 1)[:, 0]


def emit(net, h, x, u, r, st, count, delta=None, kind="direct"):
    query = s.unit(r).repeat_interleave(st.shape[1] // r.shape[1], 1)
    if delta is not None:
        count["intervene"] += len(x)
        if kind == "matrix":
            count["temporary_elements"] += st.numel()
    mode = "clean" if delta is None else ("temporary" if kind == "matrix" else kind)
    raw, _ = o.read(st, query, delta, mode)
    gate = F.silu(net.linear(cache._MIX + "z_proj", u))
    return post(net, h, x, gate, raw, count)


def run(a, site, mask, effect, kind="direct"):
    """effect receives selected row indices only. No new matrix for the suffix."""
    if site not in SITES or mask.dtype != torch.bool or mask.shape != (len(a.word),):
        raise ValueError("invalid routing")
    idx = mask.nonzero().flatten()
    other = (~mask).nonzero().flatten()
    count = Counter(
        {
            k: 0
            for k in (
                "project",
                "advance",
                "reverse",
                "output",
                "mlp",
                "intervene",
                "temporary_elements",
            )
        }
    )
    x, side = a.word, None
    stored = []
    for h, net, prev in zip(SITES, a.nets, a.prev, strict=True):
        saved, u, r = project(net, prev, x, count)
        stored.append(saved)
        if h == 4 and len(idx):
            output = torch.empty_like(x)
            if len(other):
                base = emit(
                    net, h, x[other], u[other], r[other], saved.state[other], count
                )
                output = output.index_copy(0, other, base)
        else:
            output = emit(net, h, x, u, r, saved.state, count)
        if len(idx) and site == h:
            side = emit(
                net,
                h,
                x[idx],
                u[idx],
                r[idx],
                saved.state[idx],
                count,
                effect(idx),
                kind,
            )
        elif len(idx) and site < h:
            prior = cache.Cache(prev.tail[idx], prev.state[idx])
            count["project"] += len(idx)
            count["reverse"] += len(idx)
            mem = q.resolve(a.ctx._replace(second=net, previous=prior), side)
            raw = mem.offset + (mem.direction[..., None] * prior.state).sum(-2)
            side = post(net, h, side, mem.gate, raw, count)
        x = output
    if len(idx):
        x = x.index_copy(0, idx, side)
    count["stored_elements"] = sum(t.numel() for pair in stored for t in pair)
    return Result(x, tuple(stored), dict(count))


def cache_error(x, y):
    return max(
        float((a - b).abs().max())
        for xs, ys in zip(x, y, strict=True)
        for a, b in zip(xs, ys, strict=True)
    )


def diff(x, y):
    return s.summarize(s.differences(x, y)) if len(x) else {"rows": 0, "max_abs": 0.0}


@torch.no_grad()
def study(seed):
    a = prepare(seed)
    ids = torch.arange(80)
    t = 0.025 * torch.randn(
        22, dtype=f.u.DT, generator=torch.Generator().manual_seed(seed * 100 + 7)
    )

    def effect(i):
        return f.effects(f.j.features(ids[i]), t)

    base = run(a, 4, ids < 0, None)
    rows = []
    for h in SITES:
        for label, mask in (
            ("off", ids < 0),
            ("sparse", ids % 4 == 1),
            ("all", ids >= 0),
        ):
            physical = run(a, h, mask, effect, "matrix")
            direct = run(a, h, mask, effect)
            replay = Counter(base.counts)
            if mask.any():
                small = prepare(seed, int(mask.sum()))
                extra = run(small, 4, ids[mask] < 0, None)
                # Duplicate ordinary pass as a work baseline. Exclude extra saved
                # caches as the second sequence can be discarded. No RSS claims.
                replay.update(
                    {k: v for k, v in extra.counts.items() if k != "stored_elements"}
                )
                replay["intervene"] += int(mask.sum())
            rows.append(
                {
                    "site": h,
                    "mask": label,
                    "selected": int(mask.sum()),
                    "matrix": physical.counts,
                    "direct": direct.counts,
                    "replay": dict(replay),
                    "exact": diff(physical.hidden, direct.hidden),
                    "stored_error": max(
                        cache_error(v.stored, base.stored) for v in (physical, direct)
                    ),
                    "plain": diff(physical.hidden[~mask], base.hidden[~mask]),
                    "target": diff(physical.hidden[mask], base.hidden[mask]),
                }
            )
    return {"seed": seed, "ordinary": base.counts, "rows": rows}


if __name__ == "__main__":
    f.u.setup()
    print(
        json.dumps([study(seed) for seed in o.SEEDS], sort_keys=True, allow_nan=False)
    )
