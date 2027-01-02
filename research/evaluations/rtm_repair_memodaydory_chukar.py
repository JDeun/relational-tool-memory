"""CHUKAR. Closed-loop value writes in layer-zero Dory recurrence.

Every key update contracts the modified column, even outside the write
window. The scalar innovation at the final update depends on the previous
modified read. Traces are audit-only and never supply the column method
with an internal reference, a later token, or a future innovation.
"""

import json
import math
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent, unit
from rtm_repair_memodaydory_swamphen import maxabs, same
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(3901301, 3901309)
TOL = 1e-9


class Trace(NamedTuple):
    state: torch.Tensor
    read: torch.Tensor
    amount: torch.Tensor


class Run(NamedTuple):
    trace: Trace
    h0: torch.Tensor
    h1: torch.Tensor
    h2: torch.Tensor


def trace(q, k, v, log_g, beta, *, sign, column=False, frozen=None):
    """Return the full trajectory or just the perturbation column and reads.

    sign=0 removes the intervention entirely. Frozen amounts refer only to
    the preceding unmodified read and are a separate diagnostic.
    """
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    if (
        sign not in (-1, 0, 1)
        or n % h
        or (frozen is not None and frozen.shape != (b, t, n, f))
    ):
        raise ValueError("Incompatible signed intervention")
    q = unit(q).repeat_interleave(n // h, dim=-2)
    k = unit(k).repeat_interleave(n // h, dim=-2)
    matrix = q.new_zeros(b, n, d, f)
    delta = q.new_zeros(b, n, d) if column else None
    z = q.new_zeros(b, n)
    states, reads, amounts = [], [], []
    for i in range(t):
        if sign and 5 <= i <= 12:
            previous = z if frozen is None else frozen[:, i - 1, :, 0]
            amount = torch.tanh(sign + 2 * previous)
        else:
            amount = q.new_zeros(b, n)
        decay = log_g[:, i].exp()[..., None]
        matrix = matrix * decay[..., None]
        if column:
            delta = delta * decay
        for j in range(m):
            key = k[:, i, j]
            value = v[:, i, j]
            gain = beta[:, i, j]
            if not column and j == m - 1 and sign and 5 <= i <= 12:
                value = value.clone()
                value[..., 0] += amount
            predicted = (matrix * key[..., None]).sum(-2)
            update = gain[..., None] * (value - predicted)
            matrix = matrix + key[..., None] * update[..., None, :]
            if column:
                # Subtract the two rank-one updates before forming a matrix.
                residual = -(delta * key).sum(-1)
                if j == m - 1:
                    residual = residual + amount
                delta = delta + key * (gain * residual)[..., None]
        read = (matrix * q[:, i, ..., None]).sum(-2) / math.sqrt(d)
        if column:
            read[..., 0] += (delta * q[:, i]).sum(-1) / math.sqrt(d)
        # Retain only the feedback coordinates, not a view pinning every value.
        z = read[..., 0].clone(memory_format=torch.contiguous_format)
        states.append(delta if column else matrix)
        reads.append(read)
        amounts.append(amount)
    return Trace(*(torch.stack(seq, 1) for seq in (states, reads, amounts)))


def run(net, x, sign, *, column=False, frozen=None):
    """Hook layer zero after the original projection and causal convolution."""
    seen = []

    def hook(q, k, v, g, beta):
        audit = trace(q, k, v, g, beta, sign=sign, column=column, frozen=frozen)
        seen.append(audit)
        return audit.read

    saved = net.gdp
    net.gdp = hook
    try:
        h0 = net.layer(x, 0)
    finally:
        net.gdp = saved
    (audit,) = seen
    h1 = net.layer(h0, 1)
    return Run(audit, h0, h1, net.layer(h1, 2))


def exact(a, b):
    return same((*a.trace, *a[1:]), (*b.trace, *b[1:]))


def command(run):
    return run.h2[:, 8:13].mean(1)


def errors(base, full, fold):
    difference = full.trace.state - base.trace.state
    return {
        "column": maxabs(difference[..., 0] - fold.trace.state),
        "otherColumns": maxabs(difference[..., 1:]) if difference.size(-1) > 1 else 0.0,
        "read": maxabs(full.trace.read - fold.trace.read),
        "amount": maxabs(full.trace.amount - fold.trace.amount),
        "layer0": maxabs(full.h0 - fold.h0),
        "layer1": maxabs(full.h1 - fold.h1),
        "layer2": maxabs(full.h2 - fold.h2),
        "command": maxabs(command(full) - command(fold)),
        "last": maxabs(full.h2[:, -1] - fold.h2[:, -1]),
    }


def count(x):
    return int((x.flatten(1).abs().amax(1) > TOL).sum())


def contrast(a, b):
    diffs = {
        "amount": a.trace.amount - b.trace.amount,
        "command": command(a) - command(b),
        "last": a.h2[:, -1] - b.h2[:, -1],
    }
    return {name: {"changed": count(x), "max": maxabs(x)} for name, x in diffs.items()}


def compare(net, x):
    if x.dtype != torch.float64 or x.size(1) < 14:
        raise ValueError("Need FP64 rows with a token after the write window")
    untouched = net.layer(x, 0)
    base = run(net, x, 0)
    native = maxabs(untouched - base.h0)
    full = {s: run(net, x, s) for s in (1, -1)}
    folded = {s: run(net, x, s, column=True) for s in (1, -1)}
    # Withdraw in both representations, then reapply each sign.
    undo = run(net, x, 0)
    off = run(net, x, 0, column=True)
    withdrawn = (
        exact(undo, base)
        and maxabs(off.trace.state) == 0
        and same(
            (off.trace.read, off.trace.amount, *off[1:]),
            (base.trace.read, base.trace.amount, *base[1:]),
        )
    )
    rows = []
    for sign in (1, -1):
        a, b = full[sign], folded[sign]
        fixed = run(net, x, sign, frozen=base.trace.read)
        diff = errors(base, a, b)
        diff["nativeBaseline"] = native
        # The first write amount must be identical in the two feedback regimes.
        diff["firstAmount"] = maxabs(a.trace.amount[:, 5] - fixed.trace.amount[:, 5])
        diff["preWrite"] = maxabs(a.h2[:, :5] - base.h2[:, :5])
        rows.append(
            {
                "sign": sign,
                "rows": len(x),
                "errors": diff,
                "off": contrast(a, base),
                "frozen": contrast(a, fixed),
                "fold": contrast(a, b),
                "matches": max(diff.values()) <= TOL,
                "reapplied": exact(a, run(net, x, sign))
                and exact(b, run(net, x, sign, column=True)),
                "withdrawn": withdrawn,
            }
        )
    return rows, contrast(full[1], full[-1])


def aggregate(items):
    return {
        key: {
            "changed": sum(item[key]["changed"] for item in items),
            "max": max(item[key]["max"] for item in items),
        }
        for key in items[0]
    }


def summary(rows):
    errors = {key: max(row["errors"][key] for row in rows) for key in rows[0]["errors"]}
    return {
        "signedRows": sum(r["rows"] for r in rows),
        "maxError": max(errors.values()),
        "errors": errors,
        **{
            k: all(row[k] for row in rows)
            for k in ("matches", "withdrawn", "reapplied")
        },
        **{k: aggregate([r[k] for r in rows]) for k in ("off", "frozen", "fold")},
    }


def ledger(cfg):
    heads = cfg["linear_num_value_heads"]
    col = heads * cfg["linear_key_head_dim"]
    return {
        "baseMatrix": col * cfg["linear_value_head_dim"],
        "secondMatrix": col * cfg["linear_value_head_dim"],
        "differenceColumn": col,
        "previousFirstCoordinates": heads,
        "extraFullWithFeedback": col * cfg["linear_value_head_dim"] + heads,
        "extraColumnWithFeedback": col + heads,
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    pairs = []
    for seed in SEEDS:
        cfg, w, ids = fixture(seed, rows=8, length=16)
        net = Dory(cfg, w, backend=recurrent)
        signed, pair = compare(net, w["model.embed_tokens.weight"][ids])
        rows.extend({"seed": seed, **r} for r in signed)
        pairs.append({"seed": seed, "delta": pair})
    output = {
        "summary": {
            **summary(rows),
            "rows": sum(r["rows"] for r in rows if r["sign"] == 1),
            "signDifference": aggregate([r["delta"] for r in pairs]),
        },
        "bySign": {
            str(s): summary([r for r in rows if r["sign"] == s]) for s in (1, -1)
        },
        "ledger": ledger(cfg),
        "rows": rows,
        "pairs": pairs,
        "tolerance": TOL,
        "note": (
            "The same inputs supply both signs. Changed counts use maximum absolute "
            "coordinate change above tolerance per sequence. Off, frozen and fold "
            "compare closed-loop writes to removal, original-read feedback and the "
            "column calculation. Per-sequence FP64 element counts include feedback "
            "scalars but exclude audit trajectories, shared convolution, weights and "
            "temporary buffers. No accuracy, timing or peak RSS measurement."
        ),
    }
    print(json.dumps(output, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
