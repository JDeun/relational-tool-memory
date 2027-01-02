"""TWITE. A signed nonlinear edit to all entries of the first Dory head.

The row/column decomposition of a change is independent of the recurrent
reference. Saved values are recovered from each trajectory's own prefix.
Token numbering starts at zero. Audit snapshots are never used for feedback.
"""

import json
import math
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent, unit
from rtm_repair_memodaydory_swamphen import maxabs, same
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(4201201, 4201209)
ACTIVE = range(5, 13)
TOL = 1e-9


class Trace(NamedTuple):
    state: torch.Tensor
    read: torch.Tensor
    change: torch.Tensor


class Run(NamedTuple):
    trace: Trace
    h0: torch.Tensor
    h1: torch.Tensor
    h2: torch.Tensor


def matrix(q, k, v, g, beta, sign):
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    q = unit(q).repeat_interleave(n // h, -2)
    k = unit(k).repeat_interleave(n // h, -2)
    state = q.new_zeros((b, n, d, f))
    change = q.new_zeros((b, t, d, f))
    states, reads = [], []
    for i in range(t):
        state = state * g[:, i].exp()[..., None, None]
        for j in range(m):
            key = k[:, i, j, ..., None]
            predicted = (state * key).sum(-2)
            step = beta[:, i, j, :, None] * (v[:, i, j] - predicted)
            state = state + key * step.unsqueeze(-2)
        if i == 4:
            saved = state[:, 0].clone()
        if sign and i in ACTIVE:
            change[:, i] = (sign / 4) * torch.tanh(64 * (saved - state[:, 0]))
            state[:, 0] += change[:, i]
        reads.append((state * q[:, i, ..., None]).sum(-2) / math.sqrt(d))
        states.append(state)
    return Trace(torch.stack(states, 1), torch.stack(reads, 1), change)


def expansion(q, k, v, g, beta, sign):
    """Sequential dot products; each change adds one outer product per column."""
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    count = m * t + len(ACTIVE) * f
    keys = q.new_zeros((b, count, n, d))
    steps = q.new_zeros((b, count, n, f))
    change = q.new_zeros((b, t, d, f))
    basis = torch.eye(f, dtype=q.dtype)
    reads, snapshots = [], []
    used = 0

    def dot(r):
        weights = (keys[:, :used] * r[:, None]).sum(-1)
        return (weights[..., None] * steps[:, :used]).sum(1)

    def first_head():
        return torch.bmm(keys[:, :used, 0].transpose(1, 2), steps[:, :used, 0])

    for i in range(t):
        steps[:, :used] *= g[:, i].exp()[:, None, :, None]
        for j in range(m):
            key = unit(k[:, i, j]).repeat_interleave(n // h, -2)
            steps[:, used] = beta[:, i, j, :, None] * (v[:, i, j] - dot(key))
            keys[:, used] = key
            used += 1
        if i == 4:
            saved = first_head()
        if i in ACTIVE:
            if sign:
                delta = (sign / 4) * torch.tanh(64 * (saved - first_head()))
                change[:, i] = delta
                # The c-th term is delta[:, c] times e_c transposed.
                # These columns are not unit-normalized model keys.
                keys[:, used : used + f, 0] = delta.transpose(1, 2)
                steps[:, used : used + f, 0] = basis
            # Zero entries in the removal control preserve reduction order.
            used += f
        reads.append(dot(unit(q[:, i]).repeat_interleave(n // h, -2)) / math.sqrt(d))
        snapshots.append(steps[:, :used].clone())

    states = [
        (keys[:, : s.size(1), ..., None] * s.unsqueeze(-2)).sum(1) for s in snapshots
    ]
    return Trace(torch.stack(states, 1), torch.stack(reads, 1), change)


def run(net, x, method, sign):
    seen = []

    def hook(*args):
        trace = method(*args, sign)
        seen.append(trace)
        return trace.read

    original = net.gdp
    net.gdp = hook
    try:
        h0 = net.layer(x, 0)
    finally:
        net.gdp = original
    (trace,) = seen
    h1 = net.layer(h0, 1)
    return Run(trace, h0, h1, net.layer(h1, 2))


def rank_stats(changes):
    singular = torch.linalg.svdvals(changes)
    rank = (singular > TOL).sum(-1)
    # Discard only the leading singular value, with no tolerance clipping.
    residual = torch.linalg.vector_norm(singular[..., 1:], dim=-1)
    return {
        "count": rank.numel(),
        "ranks": [int((rank == r).sum()) for r in range(3)],
        "residualSum": residual.sum().item(),
        "residualMax": maxabs(residual),
        "residualMean": residual.mean().item(),
    }


def merge(stats):
    count = sum(x["count"] for x in stats)
    total = math.fsum(x["residualSum"] for x in stats)
    return {
        "count": count,
        "ranks": [sum(x["ranks"][i] for x in stats) for i in range(3)],
        "residualSum": total,
        "residualMean": total / count,
        "residualMax": max(x["residualMax"] for x in stats),
    }


def signals(a):
    return {
        "state": a.trace.state,
        "read": a.trace.read,
        "change": a.trace.change,
        "layer0": a.h0,
        "layer1": a.h1,
        "layer2": a.h2,
        "last": a.h2[:, -1],
    }


def diff(a, b):
    other = signals(b)
    return {k: x - other[k] for k, x in signals(a).items()}


def contrast(a, b):
    return {
        k: int((x.abs().flatten(1).amax(1) > TOL).sum()) for k, x in diff(a, b).items()
    }


def stable(pair, replay):
    return all(
        same(signals(a).values(), signals(b).values())
        for a, b in zip(pair, replay, strict=True)
    )


def untouched(pair, base):
    def keep(run):
        trace = run.trace
        return (
            trace.state[:, :5],
            trace.read[:, :5],
            trace.state[:, :, 1:],
            trace.read[:, :, 1:],
        )

    return all(same(keep(a), keep(b)) for a, b in zip(pair, base, strict=True))


def compare(net, x):
    def pair(sign):
        return tuple(run(net, x, method, sign) for method in (matrix, expansion))

    base = pair(0)
    cases = {"removed": base}
    undo = again = True
    by_time = {}
    for name, sign in (("positive", 1), ("negative", -1)):
        live = pair(sign)
        cases[name] = live
        by_time[name] = {str(i): rank_stats(live[0].trace.change[:, i]) for i in ACTIVE}
        undo &= stable(base, pair(0))
        again &= stable(live, pair(sign))
    errors = {
        name: {k: maxabs(v) for k, v in diff(*p).items()} for name, p in cases.items()
    }
    errors["removed"]["native"] = maxabs(net.layer(x, 0) - base[0].h0)
    pos, neg = cases["positive"][0], cases["negative"][0]
    return {
        "rows": len(x),
        "errors": errors,
        "byTime": by_time,
        "contrasts": {
            "positiveVsRemoved": contrast(pos, base[0]),
            "negativeVsRemoved": contrast(neg, base[0]),
            "positiveVsNegative": contrast(pos, neg),
        },
        "withdrawn": undo,
        "reapplied": again,
        "otherHeadsAndPrefix": all(untouched(p, base) for p in cases.values()),
    }


def summary(rows):
    peaks = {}
    for row in rows:
        for errors in row["errors"].values():
            for k, v in errors.items():
                peaks[k] = max(peaks.get(k, 0), v)
    peak = max(peaks.values())
    by_time = {
        sign: {str(i): merge([r["byTime"][sign][str(i)] for r in rows]) for i in ACTIVE}
        for sign in ("positive", "negative")
    }
    by_sign = {s: merge(list(times.values())) for s, times in by_time.items()}
    contrasts = {
        name: {k: sum(r["contrasts"][name][k] for r in rows) for k in fields}
        for name, fields in rows[0]["contrasts"].items()
    }
    return {
        "rowsPerSign": sum(r["rows"] for r in rows),
        "maxErrors": peaks,
        "maxError": peak,
        "withinTolerance": peak <= TOL,
        "byTime": by_time,
        "bySign": by_sign,
        "combined": merge(list(by_sign.values())),
        "contrasts": contrasts,
        **{
            k: all(r[k] for r in rows)
            for k in ("withdrawn", "reapplied", "otherHeadsAndPrefix")
        },
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed in SEEDS:
        cfg, w, ids = fixture(seed, rows=8, length=16)
        x = w["model.embed_tokens.weight"][ids]
        assert x.dtype == torch.float64 and cfg["linear_num_householder"] == 3
        assert cfg["linear_key_head_dim"] == 3 and cfg["linear_value_head_dim"] == 2
        rows.append({"seed": seed, **compare(Dory(cfg, w, backend=recurrent), x)})
    result = {
        "summary": summary(rows),
        "rows": rows,
        "tolerance": TOL,
        "note": (
            "Rank bins 0, 1, 2 use singular values strictly above tolerance. "
            "Residual is the Frobenius error of the best rank-at-most-one approximation per recurrent change. "
            "Contrasts count rows exceeding tolerance. Signs share inputs. Withdrawal and reapplication replay from the original sequence. "
            "The two-column expansion can itself be refactored as a matrix."
        ),
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
