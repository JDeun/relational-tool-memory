"""PALLADIUM. Defer clean suffix updates until a continuation is requested."""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import rtm_repair_memodaydory_amethyst as a
import rtm_repair_memodaydory_lithium as l
import rtm_repair_memodaydory_tin as t
import torch

g = l.g
SEEDS = (1713101, 1713102, 1713103)
RATES = (1.25, 2.75, 4.25, 5.75, 7.25)
TAPE = ("101", "010")


class Deferred(NamedTuple):
    result: l.Run
    pending: torch.Tensor
    fields: tuple


def subset(caches, idx):
    return tuple(g.cache.Cache(c.tail[idx], c.state[idx]) for c in caches)


def replace(cache, idx, patch):
    return g.cache.Cache(
        cache.tail.index_copy(0, idx, patch.tail),
        cache.state.index_copy(0, idx, patch.state),
    )


def suffix(nets, stored, idx, fields, counts):
    """Advance exactly idx. No 4th-layer output is needed to commit the cache."""
    x, u, r = fields
    x = g.emit(nets[0], 0, x, u, r, stored[0].state[idx], counts)
    prior2, prior4 = subset(stored[1:], idx)
    mid, u, r = g.project(nets[1], prior2, x, counts)
    x = g.emit(nets[1], 2, x, u, r, mid.state, counts)
    end, u, r = g.project(nets[2], prior4, x, counts)
    updated = (stored[0], replace(stored[1], idx, mid), replace(stored[2], idx, end))
    return updated, l.Tap(nets[2], x, u, r, end.state)


def defer(stack, rows, gate, late, choose, kind):
    n = len(rows)
    counts = Counter(dict.fromkeys(("temporary_elements", "mlp", "effect_macs"), 0))
    x = stack.word
    saved, u, r = g.project(stack.nets[0], stack.prev[0], x, counts)
    stored = (saved, *stack.prev[1:])
    counts["early"] = n
    tap = l.Tap(stack.nets[0], x, u, r, saved.state)
    first = l.read(tap, l.features(rows, True), gate, kind, counts).tanh()
    mask = choose(first)
    if mask.shape != (n,) or mask.dtype != torch.bool:
        raise ValueError("invalid mask")
    idx = mask.nonzero().flatten()
    pending = (~mask).nonzero().flatten()
    fields = (x, u, r)
    last = torch.zeros_like(first)
    counts["late"] = len(idx)
    if len(idx):
        selected = tuple(v[idx] for v in fields)
        stored, end = suffix(stack.nets, stored, idx, selected, counts)
        y = l.read(end, l.features(rows[idx], False), late, kind, counts)
        last.index_copy_(0, idx, y.tanh())
    # The updated 0-state is already stored. Keep only missing rows of x, u, r.
    kept = tuple(v[pending] for v in fields)
    counts["stored_elements"] = sum(v.numel() for c in stored for v in c)
    counts["tap_per_row"] = sum(v[0].numel() for v in fields)
    counts["retained_elements"] = sum(v.numel() for v in kept)
    counts["retained_bytes"] = sum(v.numel() * v.element_size() for v in kept)
    counts["index_bytes"] = pending.numel() * pending.element_size()
    return Deferred(l.Run(first, mask, last, stored, dict(counts)), pending, kept)


def restore(stack, path, demand):
    take = demand[path.pending]
    idx = path.pending[take]
    counts = Counter()
    stored = path.result.stored
    if len(idx):
        fields = tuple(v[take] for v in path.fields)
        stored, _ = suffix(stack.nets, stored, idx, fields, counts)
    return stored, len(idx), counts


def token5(stack, stored, idx):
    word = stack.ctx.net.w["model.embed_tokens.weight"][5].expand(len(idx), -1)
    follow = stack._replace(prev=subset(stored, idx), word=word)
    return g.run(follow, 4, torch.zeros(len(idx), dtype=torch.bool), None)


def cache_diff(left, right):
    errors = [
        g.s.differences(x, y)
        for c, d in zip(left, right, strict=True)
        for x, y in zip(c, d, strict=True)
    ]
    worst = torch.stack(errors).amax(0)
    return g.s.summarize(worst) if len(worst) else {"rows": 0, "max_abs": 0.0}


def continuation(stack, path, full, demand, name):
    stored, fixed, extra = restore(stack, path, demand)
    idx = demand.nonzero().flatten()
    ready = path.result.selected | demand
    committed = cache_diff(subset(stored, ready), subset(full.stored, ready))
    stale = cache_diff(subset(path.result.stored, idx), subset(full.stored, idx))
    follow = {}
    if len(idx):
        expected = token5(stack, full.stored, idx)
        for label, previous in (("restored", stored), ("stale", path.result.stored)):
            actual = token5(stack, previous, idx)
            follow[label] = {
                "state": cache_diff(actual.stored, expected.stored),
                "output": g.diff(actual.hidden, expected.hidden),
            }
        if any(diff["rows"] for diff in follow["restored"].values()):
            raise ArithmeticError("continuation mismatch")
        follow["common_costs"] = expected.counts
    costs = path.result.costs
    total = {k: costs[k] + extra[k] for k in ("project", "advance", "output", "mlp")}
    active = costs["late"] + fixed
    if (
        committed["rows"]
        or fixed != int((demand & ~path.result.selected).sum())
        or total["mlp"] != 2 * active
        or total["project"] != len(demand) + 2 * active
        or total["advance"] != total["project"]
        or total["output"] != len(demand) + costs["late"] + 2 * active
    ):
        raise ArithmeticError("cache or work mismatch")
    return {
        "demand": name,
        "requested": len(idx),
        "restored": fixed,
        "extra": dict(extra),
        "total": total,
        "ready_cache": committed,
        "stale_cache": stale,
        "token5": follow,
    }


def verify(stack, rows, gate, late, choose, full, kind):
    path = defer(stack, rows, gate, late, choose, kind)
    v = path.result
    untouched = cache_diff(
        subset(v.stored[1:], path.pending), subset(stack.prev[1:], path.pending)
    )
    error = {
        "first": a.error(v.first, full.first),
        "last": a.error(v.last, full.last),
        "stored0": g.cache_error(v.stored[:1], full.stored[:1]),
        "pending": untouched["max_abs"],
        "mask": int((v.selected != full.selected).sum()),
        "bits": int(((v.last >= 0) != (full.last >= 0)).sum()),
    }
    n = len(rows)
    k = int(v.selected.sum())
    expected_temp = (
        stack.prev[0].state.numel() + k * stack.prev[2].state[0].numel()
        if kind == "matrix"
        else 0
    )
    if (
        max(error.values()) > g.s.TOL
        or v.costs["temporary_elements"] != expected_temp
        or v.costs["effect_macs"] != 256 * n + 128 * k
        or v.costs["retained_elements"] != (n - k) * v.costs["tap_per_row"]
    ):
        raise ArithmeticError("read or storage mismatch")
    ids = torch.arange(n)
    requests = [("none", ids < 0), ("even", ids % 2 == 0), ("all", ids >= 0)]
    return {
        "costs": v.costs,
        "errors": error,
        "cases": [
            continuation(stack, path, full, demand, name) for name, demand in requests
        ],
    }


@torch.no_grad()
def trial(model):
    seed = model["seed"]
    rows = l.grid(RATES).repeat_interleave(len(t.H) * len(t.CUES), dim=0)
    stack = g.prepare(seed, len(rows))
    law = t.Law()
    calls = []

    def choose(first):
        mask, actions = a.routes(first, law, TAPE)
        calls.append(actions)
        return mask

    gate = torch.tensor(model["weights"]["gate0"], dtype=l.DT)
    late = torch.tensor(model["weights"]["late"], dtype=l.DT)
    if gate.shape != (265,) or late.shape != (137,):
        raise ValueError("unrecognized read weights")
    full = l.run(stack, rows, 0, gate, late, choose)
    out = {
        kind: verify(stack, rows, gate, late, choose, full, kind)
        for kind in ("matrix", "direct")
    }
    if any(c != calls[0] for c in calls[1:]):
        raise ArithmeticError("control path mismatch")
    return {
        "seed": seed,
        "rows": len(rows),
        "tol": g.s.TOL,
        "selected": int(full.selected.sum()),
        "R": sum(s.count("R") for s in calls[0]),
        "F": sum(s.count("F") for s in calls[0]),
        "full": full.costs,
        **out,
    }


if __name__ == "__main__":
    g.f.u.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(m["seed"] for m in models) != SEEDS:
        raise ValueError("training seeds")
    print(json.dumps([trial(m) for m in models], sort_keys=True, allow_nan=False))
