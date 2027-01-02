"""JACKLINE: paired terminal updates from a single immutable Dory prefix.

One benchmark entry switches the table, withdraws it and then restores it.
Broadcast shares retained prefix storage. The two working states remain
independent and the temporary convolution window is a real allocation.
"""

import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import rtm_repair_memodaydory_cranse as base
import rtm_repair_memodaydory_cranse_cache as cache
import rtm_repair_memodaydory_thimble as th
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory, parallel, unit
from rtm_repair_memodaydory_wake import fixture

SEED = 1514101
BATCH, WARM, STEPS = base.BATCH, base.WARM, base.STEPS
MODES = ("serial", "packed", "shared", "joint", "direct")
PAIRS = (("packed", "serial"), ("shared", "packed"), ("shared", "serial"))
EXPECTED = {
    "serial": (23680, 2816),
    "packed": (45184, 2816),
    "shared": (23680, 2816),
    "joint": (23680, 2816),
    "direct": (1152, 768),
}


def order():
    for repeat, skip in enumerate((0, 2, 4), 1):
        for mode in MODES[skip:] + MODES[:skip]:
            yield repeat, mode


def inputs():
    cfg, weights, _ = fixture(SEED)
    net = Dory(cfg, weights, parallel)
    rng = torch.Generator().manual_seed(1000 * SEED + 15)

    def normal(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng)

    head = normal(17)  # bias, eight raw weights, eight hidden weights
    data = []
    for _ in range(4):
        prefix = normal(BATCH, 19, 8)
        logits = normal(BATCH, 2) * 2
        table = torch.where(normal(BATCH, 4) > 0, 1.0, -1.0).double()
        data.append((prefix, logits, table))
    key = base.digest([*weights.values(), head, *(z for batch in data for z in batch)])
    return net, head, data, key


@torch.no_grad()
def shared_finish(net, prefix, slots):
    """Process [all positive rows, all negative rows] without tiling the cache."""
    rows = prefix.tail.shape[0]
    if slots.ndim != 2 or slots.shape[0] != rows * 2:
        raise ValueError("Expected two slots per row")
    u, packed, decay, beta = cache._project(net, slots)
    # Expand adds a zero-stride sign axis. Materialize only the full window.
    taps = prefix.tail.unsqueeze(0).expand(2, -1, -1, -1)
    last = packed.view(2, rows, 1, -1)
    windows = torch.cat((taps, last), dim=2).flatten(0, 1).transpose(1, 2)
    v, key, q = cache._parts(net, windows)
    b, m, n, f = v.shape
    h, d = q.shape[-2:]
    # The multiplication allocates two independent writable states. The
    # expanded prefix itself is never modified or reshaped into a copy.
    factors = decay.exp().view(2, rows, n, 1, 1)
    state = (prefix.state.unsqueeze(0) * factors).flatten(0, 1)
    gates = beta.reshape(b, m, n, 1)
    for j in range(m):
        k = key[:, j, :, :, None]
        delta = gates[:, j] * (v[:, j] - (state * k).sum(-2))
        state.add_(k * delta.unsqueeze(-2))
    query = unit(q).repeat_interleave(n // h, dim=-2)
    read = (state * query[..., None]).sum(-2) / math.sqrt(d)
    gated = read.reshape(b, n * f) * F.silu(net.linear(cache._MIX + "z_proj", u))
    groups = net.norm(gated.reshape(b, h, -1)).reshape(b, n * f)
    return slots + net.linear(
        cache._MIX + "out_proj", groups * net.w[cache._MIX + "norm.weight"]
    )


def _build(net, head, mode, state, mass, table, audit):
    s = mass * table
    x = torch.cat((mass, s), 1)
    opposite = torch.cat((mass, -s), 1)
    pos, neg = shared_finish(net, state, torch.cat((x, opposite), 0)).chunk(2, 0)
    if audit is not None:
        audit.append((pos, neg))
    delta = (pos - neg) * 0.5
    if mode == "joint":
        both = torch.cat((torch.zeros_like(s), s, delta), 1)
        return delta, head[0] + both @ head[1:]
    return delta, head[0] + delta @ head[9:]


def series(net, head, batch, mode, out, *, inspect=None):
    """Measure logical carry immediately after responses, excluding common inputs."""
    if mode not in MODES:
        raise ValueError("Unregistered mode")
    if mode in ("serial", "packed", "direct"):
        return th.series(net, head, batch, mode, out, inspect=inspect)
    prefix, logits, initial = batch
    table = initial.clone()
    mass = base.masses(logits)
    state = cache.prepare(net, prefix)
    audit = [] if inspect is not None else None
    choices = [_build(net, head, mode, state, mass, table, audit)]
    out[0].copy_(choices[0][-1])
    first = th._bytes(table, mass, *state, *choices[0])
    table[:, 3].neg_()
    choices.append(_build(net, head, mode, state, mass, table, audit))
    del mass, state
    out[1].copy_(choices[1][-1])
    final = th._bytes(table, *choices[0], *choices[1])
    for i in (2, 3):
        table[:, 3].neg_()
        out[i].copy_(choices[i % 2][-1])
    if inspect is not None:
        inspect.update(choices=choices, audit=audit)
    return first, final, max(first, final)


@torch.inference_mode()
def trial(mode):
    if sys.platform != "darwin" or mode not in MODES:
        raise ValueError("Unregistered job or incompatible RSS units")
    net, head, data, key = inputs()
    out = torch.empty((WARM + STEPS, 4, BATCH), dtype=torch.float64)
    ns = [0] * (WARM + STEPS)
    ready = base.peak()
    for i in range(WARM + STEPS):
        if i == WARM:
            warm = base.peak()
            start = perf_counter_ns()
        before = perf_counter_ns()
        index = i if i < WARM else (i - WARM) % 4
        first, final, maximum = series(net, head, data[index], mode, out[i])
        ns[i] = perf_counter_ns() - before
    elapsed = perf_counter_ns() - start
    end = base.peak()
    if not out.isfinite().all():
        raise ArithmeticError("Nonfinite scores")
    return {
        "mode": mode,
        "count": 1,
        "digest": key,
        "scoreHash": base.digest(out),
        "warmNs": ns[:WARM],
        "batchNs": ns[WARM:],
        "totalNs": elapsed,
        "startPeak": ready,
        "warmPeak": warm,
        "peak": end,
        "firstCarryBytes": first,
        "carryBytes": final,
        "maxCarryBytes": maximum,
    }


def measure():
    rows = []
    for repeat, mode in order():
        data = subprocess.check_output(
            [sys.executable, __file__, "trial", mode], text=True
        )
        rows.append(dict(json.loads(data), repeat=repeat))
    return {
        "rows": rows,
        "machine": platform.machine(),
        "torch": str(torch.__version__),
    }


def _replay(net, head, batch, mode, out, ref):
    audit = {}
    sizes = series(net, head, batch, mode, out, inspect=audit)
    name = "serial" if mode == "shared" else mode
    expected = torch.stack([entry[-1][name] for entry in ref] * 2)
    error = th._error(out, expected, signs=True)
    if not torch.equal(out[2:], out[:2]):
        raise ArithmeticError("Withdrawal or reinstatement failed")
    state_error = None
    if mode != "direct":
        state_error = 0.0
        for choice, (pos, neg), (hp, hm, dh, _) in zip(
            audit["choices"], audit["audit"], ref, strict=True
        ):
            state_error = max(
                state_error,
                th._error(choice[0], dh),
                th._error(pos, hp),
                th._error(neg, hm),
            )
    return sizes, error, state_error


def comparisons(records, outputs):
    result = {}
    for left, right in PAIRS:
        comparison = base.compare(records[right]["rows"], records[left]["rows"])
        comparison["timePass"] = all(
            comparison["wins"][k] == 3 for k in ("ms", "p95Ms")
        )
        comparison["error"] = th._error(outputs[left], outputs[right], signs=True)
        result[left + "Vs" + right[0].upper() + right[1:]] = comparison
    return result


@torch.inference_mode()
def check(data):
    jobs = data["rows"]
    if [(r["repeat"], r["mode"]) for r in jobs] != list(order()):
        raise ValueError("Unexpected trial order")
    net, head, batches, key = inputs()
    refs = [th.references(net, head, batch) for batch in batches]
    records, outputs = {}, {}
    for mode in MODES:
        out = torch.empty((4, 4, BATCH), dtype=torch.float64)
        checks = [
            _replay(net, head, batch, mode, out[i], refs[i])
            for i, batch in enumerate(batches)
        ]
        if len({item[0] for item in checks}) != 1:
            raise ArithmeticError("Inconsistent carry")
        first, final, maximum = checks[0][0]
        if (first, final) != EXPECTED[mode] or maximum != max(first, final):
            raise ArithmeticError("Unexpected retained payload")
        carry = {
            "firstCarryBytes": first,
            "carryBytes": final,
            "maxCarryBytes": maximum,
        }
        actual = base.digest([*out[:WARM], *out.repeat(STEPS // 4, 1, 1)])
        rows = []
        for row in jobs:
            if row["mode"] != mode:
                continue
            if (
                row["count"] != 1
                or row["digest"] != key
                or row["scoreHash"] != actual
                or any(row[k] != v for k, v in carry.items())
            ):
                raise ArithmeticError("Trace, digest or retained size mismatch")
            rows.append(base.stats(row))
        records[mode] = {
            "rows": rows,
            "error": max(item[1] for item in checks),
            "stateError": max(
                (item[2] for item in checks if item[2] is not None), default=None
            ),
            "signs": out.numel(),
            **carry,
        }
        outputs[mode] = out
    return {"records": records, **comparisons(records, outputs)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sys.argv[1] == "trial":
        result = trial(sys.argv[2])
    elif sys.argv[1] == "measure":
        result = measure()
    elif sys.argv[1] == "check":
        result = check(json.loads(Path(sys.argv[2]).read_text()))
    else:
        raise ValueError("Unknown command")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
