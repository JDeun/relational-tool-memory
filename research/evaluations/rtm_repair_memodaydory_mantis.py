"""MANTIS. Persist feedback in a native column and fold its next read exactly.

initial() and step() need only the current three caches. The physical route
supports differentiable feedback in training. For the compact route use a
hard sign gate returning +/-1 per row; it stores one Boolean per sequence.
"""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_titanium as t
import torch
from torch.nn import functional as F

g, DT = t.g, t.DT
SEEDS = range(1892101, 1892105)
N, LENGTH, TOL = 96, 12, 1e-8
MODES = ("physical", "compact", "clean")


class Compact(NamedTuple):
    tail: torch.Tensor
    cells: torch.Tensor
    positive: torch.Tensor


class Trace(NamedTuple):
    saved: tuple
    h3: torch.Tensor
    h4: torch.Tensor
    m: torch.Tensor


def remaining(state):
    """Seven surviving three-vectors. Never retain a view into the full state."""
    first = state[:, 0, :, 1].unsqueeze(1)
    rest = state[:, 1:].transpose(2, 3).reshape(len(state), 6, 3)
    return torch.cat((first, rest), 1)


def commit(cache, m, u):
    """Post-read write: no effect on the hidden vector already emitted."""
    state = cache.state.clone()
    state[:, 0, :, 0] = m[:, None] * u
    return g.cache.Cache(cache.tail, state)


def initial(stack, m, u, mode):
    """Start with the same prefix and an initial relation independent of the words."""
    if mode not in MODES or m.ndim != 1 or u.shape != (3,):
        raise ValueError("mode, sign [N] or direction [3]")
    lo, mid, hi = (t.expand(c, len(m)) for c in stack.prev)
    if mode == "compact":
        mid = Compact(mid.tail, remaining(mid.state), m > 0)
    elif mode == "physical":
        mid = commit(mid, m, u)
    return lo, mid, hi


def native(net, h, prev, x):
    count = Counter()
    c, z, q = g.project(net, prev, x, count)
    y = g.emit(net, h, x, z, q, c.state, count)
    return c, y


def reverse(query, decay, alpha, key, v, u, positive):
    """Reverse only the overwritten column. All fields refer to head zero."""
    offset = torch.zeros_like(decay)
    for i in reversed(range(key.shape[1])):
        k = key[:, i]
        weight = alpha[:, i] * (query * k).sum(-1)
        offset = offset + weight * v[:, i]
        query = query - weight[:, None] * k
    signed = decay.exp() * (query @ u)
    return offset + torch.where(positive, signed, -signed)


def folded(net, prev, x, u):
    """Advance 21 coefficients and obtain the eighth raw output by contraction.

    There is no 24-cell intermediate recurrent matrix on this path. The
    ordinary input projections and the raw read still cover all heads.
    """
    z, packed, decay, beta = g.cache._project(net, x)
    window = torch.cat((prev.tail, packed[:, None]), 1)
    v, k, q = g.cache._parts(net, window.transpose(1, 2))
    n, m, heads, _ = v.shape
    alpha = beta.reshape(n, m, heads)
    query = g.s.unit(q).repeat_interleave(heads // q.size(1), 1) / math.sqrt(q.size(-1))
    first = reverse(
        query[:, 0],
        decay[:, 0],
        alpha[:, :, 0],
        k[:, :, 0],
        v[:, :, 0, 0],
        u,
        prev.positive,
    )
    # The other output column in this head shares its keys and gates only.
    second = g.s.advance(
        prev.cells[:, 0:1, :, None],
        decay[:, :1],
        alpha[:, :, :1],
        k[:, :, :1],
        v[:, :, :1, 1:],
    )
    rest = g.s.advance(
        prev.cells[:, 1:].reshape(n, 3, 2, 3).transpose(2, 3),
        decay[:, 1:],
        alpha[:, :, 1:],
        k[:, :, 1:],
        v[:, :, 1:],
    )
    cells = torch.cat((second[:, :, :, 0], rest.transpose(2, 3).reshape(n, 6, 3)), 1)
    right = (second[:, 0, :, 0] * query[:, 0]).sum(-1)
    others = (rest * query[:, 1:, :, None]).sum(-2)
    raw = torch.cat((torch.stack((first, right), 1)[:, None], others), 1)
    scale = F.silu(net.linear(g.cache._MIX + "z_proj", z))
    h3 = g.post(net, 2, x, scale, raw, Counter())
    return window[:, 1:].clone(), cells, h3


def step(stack, prev, word, u, gate, mode):
    """One token step. gate(h3) -> sign [N]. Feed only result.saved forward."""
    lo, mid, hi = prev
    x = stack.ctx.net.w["model.embed_tokens.weight"][word]
    lo, h1 = native(stack.nets[0], 0, lo, x)
    if mode == "compact":
        tail, cells, h3 = folded(stack.nets[1], mid, h1, u)
        m = gate(h3)
        mid = Compact(tail, cells, m > 0)
    elif mode in ("physical", "clean"):
        mid, h3 = native(stack.nets[1], 2, mid, h1)
        m = gate(h3)
        if mode == "physical":
            mid = commit(mid, m, u)
    else:
        raise ValueError("invalid route")
    hi, h4 = native(stack.nets[2], 4, hi, h3)
    return Trace((lo, mid, hi), h3, h4, m)


def errors(x, y):
    return (x - y).abs().flatten(1).amax(1)


def differences(a, b, u):
    """Audit only. Compare the compact column without expanding the matrix."""
    out = {"h3": errors(a.h3, b.h3), "h4": errors(a.h4, b.h4)}
    for h, c, d in zip(t.SITES, a.saved, b.saved, strict=True):
        out[f"tail{h}"] = errors(c.tail, d.tail)
        if h == 2:
            if isinstance(d, Compact):
                col = torch.where(d.positive[:, None], u, -u)
                cells = d.cells
            else:
                col = d.state[:, 0, :, 0]
                cells = remaining(d.state)
            out["column2"] = errors(c.state[:, 0, :, 0], col)
            out["other2"] = errors(remaining(c.state), cells)
            out["matrix2"] = torch.maximum(out["column2"], out["other2"])
        else:
            out[f"matrix{h}"] = errors(c.state, d.state)
    return out


def metrics(a, b, u):
    out = differences(a, b, u)
    if not all(bool(torch.isfinite(v).all()) for v in out.values()):
        raise ArithmeticError("invalid cache or hidden comparison")
    return {
        "decisions": int((a.m != b.m).sum()),
        "max": {k: float(v.max()) for k, v in out.items()},
        "changed": {k: int((v > TOL).sum()) for k, v in out.items()},
    }


def summary(rows):
    return {
        "decisions": sum(r["decisions"] for r in rows),
        "max": {k: max(r["max"][k] for r in rows) for k in rows[0]["max"]},
        "changed": {k: sum(r["changed"][k] for r in rows) for k in rows[0]["changed"]},
    }


def storage(caches):
    def size(parts):
        return sum(z.numel() * z.element_size() for z in parts) // len(caches[0].tail)

    return {
        "logical_cache_bytes_per_row": size(v for c in caches for v in c),
        "layer2_without_tail_bytes_per_row": size(caches[1][1:]),
        "layer2_floats_per_row": caches[1][1][0].numel(),
        "layer2_bools_per_row": int(isinstance(caches[1], Compact)),
    }


@torch.no_grad()
def run(seed):
    stack = t.make(seed)
    rng = torch.Generator().manual_seed(seed + 100)
    words = torch.randint(4, 32, (N, LENGTH), generator=rng)
    start = (2 * torch.randint(2, (N,), generator=rng) - 1).to(DT)
    u = 0.1 * F.normalize(torch.randn(3, dtype=DT, generator=rng), dim=0)
    head = F.normalize(torch.randn(8, dtype=DT, generator=rng), dim=0)
    threshold = 0.05 * torch.randn((), dtype=DT, generator=rng)

    def gate(h3):
        score = h3 @ head - threshold
        return torch.where(score >= 0, torch.ones_like(score), -torch.ones_like(score))

    state = {k: initial(stack, start, u, k) for k in MODES}
    rows = []
    for token in words.T:
        traces = {k: step(stack, state[k], token, u, gate, k) for k in MODES}
        state = {k: v.saved for k, v in traces.items()}
        rows.append(
            {k: metrics(traces["physical"], traces[k], u) for k in ("compact", "clean")}
        )
    return {
        "seed": seed,
        "distinct": int(torch.unique(words, dim=0).size(0)),
        "direction": u.tolist(),
        "head": head.tolist(),
        "threshold": float(threshold),
        "storage": {k: storage(state[k]) for k in MODES},
        "steps": rows,
    }


if __name__ == "__main__":
    t.setup()
    cases = [run(seed) for seed in SEEDS]
    totals = {
        k: summary([row[k] for case in cases for row in case["steps"]])
        for k in ("compact", "clean")
    }
    print(
        json.dumps(
            {
                "cases": cases,
                "summary": totals,
                "n": N,
                "length": LENGTH,
                "tol": TOL,
                "compact_full_layer2_matrix_in_step": False,
                "audit_only_rebuilt_column_elements_per_row": 3,
                "storage_excludes": [
                    "shared weights",
                    "working tensors",
                    "audit traces",
                    "allocator",
                ],
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
