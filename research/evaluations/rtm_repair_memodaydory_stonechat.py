"""STONECHAT. Compare causal key feedback against its exact dot-product expansion.

State snapshots are audit outputs only. Storage counts are persistent recurrence
elements per row, excluding shared inputs, previous read, outputs and scratch.
"""

import json
import math
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent, unit
from rtm_repair_memodaydory_swamphen import maxabs, same
from rtm_repair_memodaydory_wake import fixture

TOL = 1e-9


class Trace(NamedTuple):
    state: torch.Tensor
    read: torch.Tensor
    choice: torch.Tensor


class Run(NamedTuple):
    trace: Trace
    h0: torch.Tensor
    h1: torch.Tensor
    h2: torch.Tensor


def change(k, v, i, prev, sign):
    coord = prev.abs().argmax(-1)
    s = torch.where(prev.gather(1, coord[:, None]).squeeze(1) < 0, -sign, sign)
    key = k[:, i, -1].clone()
    value = v[:, i, -1].clone()
    key[:, 0] += 0.5 * s[:, None] * k[:, i - 1, -1, 0]
    mask = torch.nn.functional.one_hot(coord, v.size(-1))
    delta = v[:, i - 1, -1, :2] - v[:, i, -1, :2]
    value[:, :2] += 0.5 * s[:, None, None] * delta * mask[:, None]
    return key, value, torch.stack((coord, s), 1)


def trace(q, k, v, g, beta, sign, direct=False, frozen=None, ends=False):
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    assert n == 2 * h and sign in (-1, 0, 1)
    q = unit(q)
    reads, states = [], []
    choices = q.new_zeros((b, t, 2), dtype=torch.long)
    choices[:, :, 0] = -1
    if direct:
        keys = q.new_empty((b, t * m, h, d))
        steps = q.new_empty((b, t * m, n, f))

        def dot(r, count):
            weight = (keys[:, :count] * r[:, None]).sum(-1).repeat_interleave(2, -1)
            return (weight[..., None] * steps[:, :count]).sum(1)
    else:
        state = q.new_zeros((b, n, d, f))
    for i in range(t):
        decay = g[:, i].exp()
        if direct:
            steps[:, : i * m] *= decay[:, None, :, None]
        else:
            state = state * decay[..., None, None]
        for j in range(m):
            u = i * m + j
            key, value = k[:, i, j], v[:, i, j]
            if sign and j == m - 1 and (i in (5, 12) if ends else 5 <= i <= 12):
                prev = reads[-1][:, 0] if frozen is None else frozen[:, i - 1, 0]
                key, value, choices[:, i] = change(k, v, i, prev, sign)
            key = unit(key)
            scale = beta[:, i, j, :, None]
            if direct:
                keys[:, u] = key
                steps[:, u] = scale * (value - dot(key, u))
            else:
                column = key.repeat_interleave(2, 1)[..., None]
                step = scale * (value - (state * column).sum(-2))
                state = state + column * step.unsqueeze(-2)
        count = (i + 1) * m
        if direct:
            out = dot(q[:, i], count)
            states.append(steps[:, :count].clone())
        else:
            out = (state * q[:, i].repeat_interleave(2, 1)[..., None]).sum(-2)
            states.append(state)
        reads.append(out / math.sqrt(d))
    if direct:
        # Materialize only after the last prediction, never in the feedback loop.
        states = [
            (
                keys[:, : s.size(1)].repeat_interleave(2, -2)[..., None]
                * s.unsqueeze(-2)
            ).sum(1)
            for s in states
        ]
    return Trace(torch.stack(states, 1), torch.stack(reads, 1), choices)


def run(net, x, sign, direct=False, frozen=None, ends=False):
    captured = []

    def hook(*args):
        result = trace(*args, sign, direct, frozen, ends)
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


def signals(a):
    return {
        "state": a.trace.state,
        "read": a.trace.read,
        "layer0": a.h0,
        "layer1": a.h1,
        "layer2": a.h2,
        "command": a.h2[:, 8:13].mean(1),
        "last": a.h2[:, -1],
    }


def identical(a, b):
    return same((*a.trace, *a[1:]), (*b.trace, *b[1:]))


def errors(a, b):
    right = signals(b)
    return {k: maxabs(x - right[k]) for k, x in signals(a).items()}


def differences(a, b):
    left, right = signals(a), signals(b)
    result = {
        k: int(((left[k] - right[k]).abs().flatten(1).amax(1) > TOL).sum())
        for k in ("state", "command", "last")
    }
    ca, cb = a.trace.choice, b.trace.choice
    active = (ca[..., 1] != 0) & (cb[..., 1] != 0)
    result["sharedWrites"] = int(active.sum())
    result["differentSchedule"] = int(((ca[..., 1] != 0) ^ (cb[..., 1] != 0)).sum())
    result["coordinate"] = int((active & (ca[..., 0] != cb[..., 0])).sum())
    result["sign"] = int((active & (ca[..., 1] != cb[..., 1])).sum())
    result["choiceChangedRows"] = int((active & (ca != cb).any(-1)).any(1).sum())
    return result


def compare(net, x):
    def pair(sign, mode="live", baseline=None):
        return tuple(
            run(
                net,
                x,
                sign,
                d,
                baseline[d].trace.read if mode == "frozen" else None,
                mode == "ends",
            )
            for d in (0, 1)
        )

    base = pair(0)
    raw = maxabs(net.layer(x, 0) - base[0].h0)
    signed = {s: pair(s) for s in (-1, 1)}
    rows = []
    for s, live in signed.items():
        cases = {
            "live": live,
            "removed": base,
            "frozen": pair(s, "frozen", base),
            "ends": pair(s, "ends"),
        }
        checks = {k: errors(*p) for k, p in cases.items()}
        contrasts = {
            k: differences(live[0], p[0]) for k, p in cases.items() if k != "live"
        }
        if s == 1:
            contrasts["opposite"] = differences(live[0], signed[-1][0])
        withdrawn = pair(0)
        again = pair(s)
        rows.append(
            {
                "sign": s,
                "errors": checks,
                "rawError": raw,
                "maxError": max(raw, *(max(e.values()) for e in checks.values())),
                "choicesMatch": all(
                    torch.equal(a.trace.choice, b.trace.choice)
                    for a, b in cases.values()
                ),
                "untouched": all(
                    torch.equal(
                        base[d].trace.state[:, :, 2:], p[d].trace.state[:, :, 2:]
                    )
                    for p in cases.values()
                    for d in (0, 1)
                ),
                "withdrawn": all(
                    identical(a, b) for a, b in zip(base, withdrawn, strict=True)
                ),
                "reapplied": all(
                    identical(a, b) for a, b in zip(live, again, strict=True)
                ),
                "contrasts": contrasts,
            }
        )
    return rows


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed in range(4101101, 4101109):
        cfg, w, ids = fixture(seed, rows=8, length=16)
        net = Dory(cfg, w, backend=recurrent)
        x = w["model.embed_tokens.weight"][ids]
        assert x.dtype == torch.float64
        rows.extend(dict(seed=seed, **r) for r in compare(net, x))
    peak = max(r["maxError"] for r in rows)
    flags = {
        k: all(r[k] for r in rows)
        for k in ("choicesMatch", "untouched", "withdrawn", "reapplied")
    }
    totals = {}
    for r in rows:
        for name, values in r["contrasts"].items():
            total = totals.setdefault(name, {k: 0 for k in values})
            for k, v in values.items():
                total[k] += v
    h, d = cfg["linear_num_key_heads"], cfg["linear_key_head_dim"]
    n, f = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
    updates = x.size(1) * cfg["linear_num_householder"]
    storage = {"matrix": n * d * f, "keys": updates * h * d, "steps": updates * n * f}
    storage["expansion"] = storage["keys"] + storage["steps"]
    summary = dict(
        **flags,
        maxError=peak,
        withinTolerance=peak <= TOL,
        contrasts=totals,
        storagePerRow=storage,
        signedRows=len(rows) * x.size(0),
        oppositePairs=len(rows) * x.size(0) // 2,
    )
    print(
        json.dumps(
            {"summary": summary, "rows": rows, "tolerance": TOL},
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
