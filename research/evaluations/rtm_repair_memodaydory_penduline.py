"""PENDULINE. Causal partial restoration of one Dory head.

Token numbers start at zero. The expansion obtains its own saved entries and
argmax indices from the past outer products. Complete states are reconstructed
for the audit only after every read. Neither implementation sees the other's
decisions. This is a public random FP64 fixture, not a benchmark of the 4B model.
"""

import json
import math
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent, unit
from rtm_repair_memodaydory_swamphen import maxabs, same
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(4201101, 4201109)
TOL = 1e-9
ACTIVE = range(5, 13)


class Trace(NamedTuple):
    state: torch.Tensor
    read: torch.Tensor
    choice: torch.Tensor
    delta: torch.Tensor


class Run(NamedTuple):
    trace: Trace
    h0: torch.Tensor
    h1: torch.Tensor
    h2: torch.Tensor


def select(current, saved, sign):
    """Return the first largest-magnitude entry in row-major order, and shift."""
    if sign not in (-1, 1):
        raise ValueError("Expected signed evidence")
    flat = current.flatten(1)
    index = flat.abs().argmax(1, keepdim=True)
    x = flat.gather(1, index)
    target = saved.flatten(1).gather(1, index) if sign > 0 else torch.zeros_like(x)
    delta = (target - x) * x.abs() / (1 + x.abs())
    return index[:, 0], delta[:, 0]


def matrix(q, k, v, g, beta, sign):
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    q = unit(q).repeat_interleave(n // h, -2)
    k = unit(k).repeat_interleave(n // h, -2)
    rows = torch.arange(b)
    state = q.new_zeros(b, n, d, f)
    choice = q.new_full((b, t), -1, dtype=torch.long)
    delta = q.new_zeros((b, t))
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
        if i in ACTIVE and sign:
            index, shift = select(state[:, 0], saved, sign)
            choice[:, i], delta[:, i] = index, shift
            state[rows, 0, index // f, index % f] += shift
        states.append(state)
        reads.append((state * q[:, i, ..., None]).sum(-2) / math.sqrt(d))
    return Trace(torch.stack(states, 1), torch.stack(reads, 1), choice, delta)


def expansion(q, k, v, g, beta, sign):
    """Compute reads by causal inner products over decayed innovations."""
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    if sign not in (-1, 0, 1):
        raise ValueError("Invalid sign")
    rows = torch.arange(b)
    keys = q.new_zeros((b, m * t + len(ACTIVE), n, d))
    steps = q.new_zeros((b, m * t + len(ACTIVE), n, f))
    choice = q.new_full((b, t), -1, dtype=torch.long)
    delta = q.new_zeros((b, t))
    reads, snapshots = [], []
    used = 0

    def dot(vector):
        norm = unit(vector).repeat_interleave(n // h, -2)
        coef = (keys[:, :used] * norm[:, None]).sum(-1)
        return (steps[:, :used] * coef[..., None]).sum(1)

    def entries():
        # Directly sum each of the first head's d*f coordinates.
        left = keys[:, :used, 0].transpose(1, 2)
        return torch.bmm(left, steps[:, :used, 0]).flatten(1)

    for i in range(t):
        steps[:, :used] *= g[:, i].exp()[:, None, :, None]
        for j in range(m):
            raw = k[:, i, j]
            estimate = dot(raw)
            keys[:, used] = unit(raw).repeat_interleave(n // h, -2)
            steps[:, used] = beta[:, i, j, :, None] * (v[:, i, j] - estimate)
            used += 1
        if i == 4:
            saved = entries()
        if i in ACTIVE:
            if sign:
                current = entries()
                index = current.abs().argmax(1)
                x = current[rows, index]
                target = saved[rows, index] if sign > 0 else 0
                shift = (target - x) * x.abs() / (1 + x.abs())
                choice[:, i], delta[:, i] = index, shift
                keys[rows, used, 0, index // f] = 1
                steps[rows, used, 0, index % f] = shift
            # A zero slot when removed keeps reduction order identical on
            # the untouched heads across ablations.
            used += 1
        reads.append(dot(q[:, i]) / math.sqrt(d))
        snapshots.append(steps[:, :used].clone())
    states = [
        (keys[:, : s.size(1), ..., None] * s.unsqueeze(-2)).sum(1) for s in snapshots
    ]
    return Trace(torch.stack(states, 1), torch.stack(reads, 1), choice, delta)


def run(net, x, method, sign):
    captured = []

    def hook(*args):
        result = method(*args, sign)
        captured.append(result)
        return result.read

    original = net.gdp
    net.gdp = hook
    try:
        h0 = net.layer(x, 0)
    finally:
        net.gdp = original
    (audit,) = captured
    h1 = net.layer(h0, 1)
    return Run(audit, h0, h1, net.layer(h1, 2))


def outputs(a):
    return {
        "state": a.trace.state,
        "read": a.trace.read,
        "delta": a.trace.delta,
        "layer0": a.h0,
        "layer1": a.h1,
        "layer2": a.h2,
        "last": a.h2[:, -1],
    }


def errors(a, b):
    other = outputs(b)
    return {k: maxabs(x - other[k]) for k, x in outputs(a).items()}


def contrast(a, b):
    other = outputs(b)
    result = {
        k: int(((x - other[k]).abs().flatten(1).amax(1) > TOL).sum())
        for k, x in outputs(a).items()
    }
    active = (a.trace.choice >= 0) & (b.trace.choice >= 0)
    result["differentChoices"] = int(
        (active & (a.trace.choice != b.trace.choice)).sum()
    )
    return result


def identical(pair, replay):
    return all(
        same((*a.trace, *a[1:]), (*b.trace, *b[1:]))
        for a, b in zip(pair, replay, strict=True)
    )


def untouched(live, base):
    def keep(x):
        return (
            x.trace.state[:, :5],
            x.trace.read[:, :5],
            x.trace.state[:, :, 1:],
            x.trace.read[:, :, 1:],
        )

    return all(same(keep(x), keep(y)) for x, y in zip(live, base, strict=True))


def compare(net, x):
    def pair(sign):
        return tuple(run(net, x, method, sign) for method in (matrix, expansion))

    clean = pair(0)
    native_error = maxabs(clean[0].h0 - net.layer(x, 0))
    controls = {"removed": clean}
    checks = {"removed": errors(*clean)}
    differences = {}
    undo = again = True
    counts = {}
    selected = {}
    for name, sign in (("positive", 1), ("negative", -1)):
        live = pair(sign)
        controls[name] = live
        checks[name] = errors(*live)
        differences[name + "VsRemoved"] = contrast(live[0], clean[0])
        counts[name] = int((live[0].trace.delta.abs() > TOL).sum())
        selected[name] = int((live[0].trace.choice >= 0).sum())
        if selected[name] != len(x) * len(ACTIVE):
            raise ArithmeticError("Unexpected selection count")
        undo &= identical(clean, pair(0))
        again &= identical(live, pair(sign))
    differences["positiveVsNegative"] = contrast(
        controls["positive"][0], controls["negative"][0]
    )
    return {
        "rows": len(x),
        "nativeError": native_error,
        "errors": checks,
        "contrasts": differences,
        "nonzeroWrites": counts,
        "selections": selected,
        "choicesMatch": all(
            torch.equal(a.trace.choice, b.trace.choice) for a, b in controls.values()
        ),
        "otherHeadsAndPrefix": all(untouched(p, clean) for p in controls.values()),
        "withdrawn": undo,
        "reapplied": again,
    }


def summary(rows):
    peak = {
        k: max(r["errors"][arm][k] for r in rows for arm in r["errors"])
        for k in rows[0]["errors"]["removed"]
    }
    peak["native"] = max(r["nativeError"] for r in rows)
    contrasts = {
        name: {k: sum(r["contrasts"][name][k] for r in rows) for k in values}
        for name, values in rows[0]["contrasts"].items()
    }
    flags = {
        k: all(r[k] for r in rows)
        for k in ("choicesMatch", "otherHeadsAndPrefix", "withdrawn", "reapplied")
    }
    total = sum(r["rows"] for r in rows)
    return {
        **flags,
        "rowsPerSign": total,
        "selectionsPerSign": len(ACTIVE) * total,
        "nonzeroWrites": {
            s: sum(r["nonzeroWrites"][s] for r in rows)
            for s in ("positive", "negative")
        },
        "maxErrors": peak,
        "maxError": max(peak.values()),
        "withinTolerance": max(peak.values()) <= TOL,
        "expansionMatches": flags["choicesMatch"] and max(peak.values()) <= TOL,
        "contrasts": contrasts,
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed in SEEDS:
        cfg, w, ids = fixture(seed, rows=8, length=16)
        x = w["model.embed_tokens.weight"][ids]
        assert x.dtype == torch.float64 and x.size(-1) == 8
        assert (
            cfg["linear_num_householder"] == 3
            and cfg["linear_key_head_dim"] == 3
            and cfg["linear_value_head_dim"] == 2
        )
        rows.append({"seed": seed, **compare(Dory(cfg, w, backend=recurrent), x)})
    result = {
        "summary": summary(rows),
        "rows": rows,
        "tolerance": TOL,
        "note": (
            "Contrasts count rows above tolerance. differentChoices counts differing selections on jointly active positions. "
            "nonzeroWrites counts individual changes exceeding tolerance. Signed comparisons share the same inputs. "
            "Replays start from the original input."
        ),
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
