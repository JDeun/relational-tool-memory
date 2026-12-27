"""TATTLER. A closed-loop value update followed by a simultaneous key/value edit.

The reference runs unmodified and edited matrices separately. The expansion
advances only the unmodified matrix and a list of outer products. It never
uses a reference read to drive its second write. Dense reconstructions
are created after the last query for the audit only.
"""

import json
import math
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent, unit
from rtm_repair_memodaydory_swamphen import maxabs, same
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(4001101, 4001109)
H, I, J = 2, 5, 8
TOL = 1e-9


class Trace(NamedTuple):
    # State includes every sub-update, not just the last one in a token.
    state: torch.Tensor
    read: torch.Tensor
    key: torch.Tensor
    writes: torch.Tensor
    counts: tuple


class Run(NamedTuple):
    trace: Trace
    h0: torch.Tensor
    h1: torch.Tensor
    h2: torch.Tensor


def validate(q, v, sign):
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    if sign not in (-1, 0, 1) or t <= J or n % h or not m:
        raise ValueError("Expected a signed edit and complete grouped heads")
    return b, t, h, d, m, n, f


def shift(v, token, sign, reads):
    """Use the original last-update values and the previous pre-gate read."""
    if not sign or token not in (I, J):
        return None
    if token == I:
        return (0.5 * sign) * (v[:, H, -1] - v[:, I, -1])
    z = reads[-1]
    rms = (z.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    return 0.5 * (v[:, J, -1] - v[:, I, -1]) * torch.tanh(sign + z / rms)


def reference(q, k, v, log_g, beta, *, sign, change_key):
    """Full independent trajectory with the key edit before normalization."""
    b, t, h, d, m, n, f = validate(q, v, sign)
    keys = k.clone()
    if sign and change_key:
        keys[:, J, -1] += 0.5 * sign * k[:, I, -1]
    keys = unit(keys).repeat_interleave(n // h, dim=-2)
    queries = unit(q).repeat_interleave(n // h, dim=-2)
    state = q.new_zeros(b, n, d, f)
    states, reads = [], []
    writes = q.new_zeros(b, 2, n, f)
    for token in range(t):
        state = state * log_g[:, token].exp()[..., None, None]
        delta = shift(v, token, sign, reads)
        for j in range(m):
            value = v[:, token, j]
            if j == m - 1 and delta is not None:
                value = value + delta
                writes[:, int(token == J)] = delta
            key = keys[:, token, j, ..., None]
            predicted = (state * key).sum(-2)
            step = beta[:, token, j, :, None] * (value - predicted)
            state = state + key * step.unsqueeze(-2)
            states.append(state)
        reads.append((state * queries[:, token, ..., None]).sum(-2) / math.sqrt(d))
    return Trace(
        torch.stack(states, 1).unflatten(1, (t, m)),
        torch.stack(reads, 1),
        keys[:, J, -1],
        writes,
        (),
    )


def product(matrix, terms, key):
    """Read the corrected state without forming a second dense matrix."""
    out = (matrix * key[..., None]).sum(-2)
    for left, right in terms:
        out = out + (left * key).sum(-1, keepdim=True) * right
    return out


def contract(terms, key, gain):
    """A common update applies (I - beta k k^T) to every left factor."""
    return [
        (left - key * (gain * (left * key).sum(-1, keepdim=True)), right)
        for left, right in terms
    ]


def reconstruct(matrix, terms):
    """Audit only, after all trajectory decisions have been made."""
    for left, right in terms:
        matrix = matrix + left[..., None] * right.unsqueeze(-2)
    return matrix


def expand(q, k, v, log_g, beta, *, sign, change_key):
    b, t, h, d, m, n, f = validate(q, v, sign)
    queries = unit(q).repeat_interleave(n // h, dim=-2)
    keys = unit(k).repeat_interleave(n // h, dim=-2)
    edited_key = keys[:, J, -1]
    if sign and change_key:
        raw = k[:, J, -1] + (0.5 * sign) * k[:, I, -1]
        edited_key = unit(raw).repeat_interleave(n // h, dim=-2)
    base = q.new_zeros(b, n, d, f)
    terms = []
    counts, history, reads = [], [], []
    writes = q.new_zeros(b, 2, n, f)
    for token in range(t):
        decay = log_g[:, token].exp()[..., None]
        base = base * decay[..., None]
        terms = [(left * decay, right) for left, right in terms]
        delta = shift(v, token, sign, reads)
        if delta is not None:
            writes[:, int(token == J)] = delta
        for j in range(m):
            key = keys[:, token, j]
            value = v[:, token, j]
            gain = beta[:, token, j, :, None]
            old_step = gain * (value - (base * key[..., None]).sum(-2))
            if j == m - 1 and token == J and change_key and sign:
                # Both innovations must see their own PRE-update matrix.
                # The existing difference is retained, not contracted twice.
                new_step = gain * (value + delta - product(base, terms, edited_key))
                terms.extend(((edited_key.clone(), new_step), (key.clone(), -old_step)))
            else:
                terms = contract(terms, key, gain)
                if j == m - 1 and delta is not None:
                    terms.append((key.clone(), gain * delta))
            base = base + key[..., None] * old_step.unsqueeze(-2)
            # Terms and matrices are advanced out of place, so these diagnostic
            # views cannot change the next query or the second innovation.
            history.append((base, tuple(terms)))
        reads.append(product(base, terms, queries[:, token]) / math.sqrt(d))
        counts.append(len(terms))
    states = torch.stack([reconstruct(*snapshot) for snapshot in history], 1)
    return Trace(
        states.unflatten(1, (t, m)),
        torch.stack(reads, 1),
        edited_key,
        writes,
        tuple(counts),
    )


def run(net, x, sign, *, factors=False, change_key=True):
    """Intercept only layer zero, after convolution and before key normalization."""
    captured = []

    def hook(q, k, v, g, beta):
        fn = expand if factors else reference
        result = fn(q, k, v, g, beta, sign=sign, change_key=change_key)
        captured.append(result)
        return result.read

    backend = net.gdp
    net.gdp = hook
    try:
        h0 = net.layer(x, 0)
    finally:
        net.gdp = backend
    (audit,) = captured
    h1 = net.layer(h0, 1)
    return Run(audit, h0, h1, net.layer(h1, 2))


def identical(left, right):
    return left.trace.counts == right.trace.counts and same(
        (*left.trace[:4], *left[1:]), (*right.trace[:4], *right[1:])
    )


def difference(left, right):
    return {
        "state": left.trace.state - right.trace.state,
        "read": left.trace.read - right.trace.read,
        "key": left.trace.key - right.trace.key,
        "writes": left.trace.writes - right.trace.writes,
        "layer0": left.h0 - right.h0,
        "layer1": left.h1 - right.h1,
        "layer2": left.h2 - right.h2,
        "command": left.h2[:, 8:13].mean(1) - right.h2[:, 8:13].mean(1),
        "last": left.h2[:, -1] - right.h2[:, -1],
    }


def errors(a, b):
    return {k: maxabs(x) for k, x in difference(a, b).items()}


def contrast(a, b):
    return {
        key: {
            "changed": int((x.abs().flatten(1).amax(1) > TOL).sum()),
            "max": maxabs(x),
        }
        for key, x in difference(a, b).items()
    }


def ledger(cfg, counts):
    n = cfg["linear_num_value_heads"]
    d = cfg["linear_key_head_dim"]
    f = cfg["linear_value_head_dim"]
    matrix = n * d * f
    elements = [count * n * (d + f) for count in counts]
    return {
        "termsPerHead": list(counts),
        "elements": elements,
        "factorPeak": max(elements),
        "factorBytesFP64": 8 * max(elements),
        "secondMatrix": matrix,
        "previousRead": n * f,
        "smallerThanSecondAtEnd": elements[-1] < matrix,
    }


def compare(net, x):
    if x.dtype != torch.float64 or x.size(1) < 14:
        raise ValueError("Expected FP64 commands with a later final token")
    plain = run(net, x, 0)
    short_plain = run(net, x, 0, factors=True)
    native = maxabs(plain.h0 - net.layer(x, 0))
    full = {s: run(net, x, s) for s in (1, -1)}
    short = {s: run(net, x, s, factors=True) for s in (1, -1)}
    undo = run(net, x, 0)
    short_off = run(net, x, 0, factors=True)
    withdrawn = identical(plain, undo) and identical(short_plain, short_off)
    rows = []
    costs = {}
    for sign in (1, -1):
        ref, expanded = full[sign], short[sign]
        simple = run(net, x, sign, change_key=False)
        simple_short = run(net, x, sign, change_key=False, factors=True)
        checks = errors(ref, expanded)
        other = errors(simple, simple_short)
        # Only the last key at J changes between these two edited models.
        # Check causal isolation even within the token's earlier sub-updates.
        checks["beforeKey"] = max(
            maxabs(ref.trace.state[:, :J] - simple.trace.state[:, :J]),
            maxabs(ref.trace.state[:, J, :-1] - simple.trace.state[:, J, :-1])
            if ref.trace.state.size(2) > 1
            else 0.0,
            maxabs(ref.trace.writes - simple.trace.writes),
        )
        checks["beforeFirst"] = maxabs(ref.h2[:, :I] - plain.h2[:, :I])
        checks["nativeBaseline"] = native
        checks["removed"] = max(errors(plain, short_off).values())
        terms = expanded.trace.counts
        reduced = simple_short.trace.counts
        for name, counts, final in (
            ("keyAndValue", terms, 3),
            ("valueOnly", reduced, 2),
        ):
            expected = (0,) * I + (1,) * (J - I) + (final,) * (x.size(1) - J)
            if counts != expected:
                raise ArithmeticError("Unexpected factor count")
            cost = ledger(net.c, counts)
            if costs.setdefault(name, cost) != cost:
                raise ArithmeticError("Storage changed with sign")
        rows.append(
            {
                "sign": sign,
                "rows": len(x),
                "errors": checks,
                "valueFoldErrors": other,
                "matches": max(*checks.values(), *other.values()) <= TOL,
                "withdrawn": withdrawn,
                "reapplied": identical(ref, run(net, x, sign))
                and identical(expanded, run(net, x, sign, factors=True)),
                "valueOnly": contrast(ref, simple),
                "off": contrast(ref, plain),
            }
        )
    return rows, contrast(full[1], full[-1]), costs


def aggregate(items):
    return {
        key: {
            "changed": sum(item[key]["changed"] for item in items),
            "max": max(item[key]["max"] for item in items),
        }
        for key in items[0]
    }


def summary(rows):
    maxima = {
        name: {key: max(row[name][key] for row in rows) for key in rows[0][name]}
        for name in ("errors", "valueFoldErrors")
    }
    return {
        "signedRows": sum(row["rows"] for row in rows),
        "maxError": max(v for group in maxima.values() for v in group.values()),
        **maxima,
        **{
            k: all(row[k] for row in rows)
            for k in ("matches", "withdrawn", "reapplied")
        },
        **{k: aggregate([row[k] for row in rows]) for k in ("valueOnly", "off")},
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, pairs = [], []
    storage = None
    for seed in SEEDS:
        cfg, w, ids = fixture(seed, rows=8, length=16)
        net = Dory(cfg, w, backend=recurrent)
        signed, delta, cost = compare(net, w["model.embed_tokens.weight"][ids])
        if storage is not None and cost != storage:
            raise ArithmeticError("Inconsistent factor ledger")
        storage = cost
        rows.extend({"seed": seed, **row} for row in signed)
        pairs.append({"seed": seed, "delta": delta})
    result = {
        "summary": {
            **summary(rows),
            "rows": sum(r["rows"] for r in rows if r["sign"] == 1),
            "signDifference": aggregate([pair["delta"] for pair in pairs]),
        },
        "bySign": {
            str(s): summary([r for r in rows if r["sign"] == s]) for s in (1, -1)
        },
        "ledger": storage,
        "rows": rows,
        "pairs": pairs,
        "tolerance": TOL,
        "note": (
            "Zero-based tokens. State errors include each sub-update. Changed counts "
            "use the maximum absolute difference per input sequence. Both signs use "
            "the same rows. ValueOnly compares full models with and without the key "
            "change. Factor counts are per sequence, with separate left and right "
            "vectors per value head. The previous pre-gate read is listed separately. "
            "Storage excludes the baseline, projected inputs, audit traces, weights "
            "and temporary buffers. No task accuracy, latency or RSS measurement."
        ),
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
