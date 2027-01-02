"""CRANSE. Local cost after location selection, including cache construction.

This is an operator benchmark, not a quality trial. The two internal paths
must match each other. The direct path implements a different known read.
"""

import hashlib
import json
import platform
import resource
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import rtm_repair_memodaydory_cranse_cache as cache
import torch
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_wake import fixture

SEED = 1496101
BATCH = 16
WARM = 2
STEPS = 24
CASES = (0, 1, 4, 16)
MODES = ("full", "cache", "direct")
METRICS = ("ms", "p95Ms", "peak", "extra")


def order():
    for count in CASES:
        for j in range(3):
            for mode in MODES[j:] + MODES[:j]:
                yield count, j + 1, mode


def digest(items):
    h = hashlib.sha256()
    for tensor in items:
        h.update(memoryview(tensor.contiguous().numpy()))
    return h.hexdigest()


def inputs():
    cfg, w, _ = fixture(SEED)
    net = Dory(cfg, w, parallel)
    rng = torch.Generator().manual_seed(1000 * SEED + 15)

    def normal(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng)

    head = normal(9)
    data = []
    for _ in range(4):
        prefix = normal(BATCH, 19, 8)
        logits = normal(BATCH, 2) * 2
        table = torch.where(normal(BATCH, 4) > 0, 1.0, -1.0).double()
        data.append((prefix, logits, table))
    return (
        net,
        head,
        data,
        digest([*w.values(), head, *(z for batch in data for z in batch)]),
    )


def masses(logits):
    p, q = logits.sigmoid().unbind(1)
    return torch.stack(((1 - p) * (1 - q), (1 - p) * q, p * (1 - q), p * q), 1)


def last_value(net, prefix, code):
    return net.layer(torch.cat((prefix, code[:, None]), 1), 0)[:, -1]


def read(x, head):
    return (head[0] + x @ head[1:]) / (1 + x.square().sum(1)).sqrt()


def series(net, head, inputs, mode, count, out):
    # A change, withdrawal and reinstatement alternate the fourth entry.
    prefix, logits, base = inputs
    table = base.clone()
    mass = masses(logits)
    state = cache.prepare(net, prefix) if mode == "cache" else ()
    for j in range(1 + 3 * count):
        if j:
            table[:, 3].neg_()
        signed = mass * table
        if mode == "direct":
            value = signed.sum(1)
        else:
            code = torch.cat((mass, signed), 1)
            hidden = (
                cache.finish(net, state, code)
                if mode == "cache"
                else last_value(net, prefix, code)
            )
            value = read(hidden, head)
        out[j].copy_(value)
    # Logical carry, excluding constant weights and the output log.
    carry = (table, mass, *state) if mode != "full" else (table, mass, prefix)
    return sum(z.numel() * z.element_size() for z in carry)


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


@torch.inference_mode()
def trial(count, mode):
    if sys.platform != "darwin" or count not in CASES or mode not in MODES:
        raise ValueError("Unregistered job or incompatible RSS units")
    net, head, data, key = inputs()
    out = torch.empty((WARM + STEPS, 3 * count + 1, BATCH), dtype=torch.float64)
    ns = [0] * (WARM + STEPS)
    ready = peak()
    for i in range(WARM + STEPS):
        if i == WARM:
            warm = peak()
            start = perf_counter_ns()
        before = perf_counter_ns()
        index = i if i < WARM else (i - WARM) % 4
        size = series(net, head, data[index], mode, count, out[i])
        ns[i] = perf_counter_ns() - before
    elapsed = perf_counter_ns() - start
    end = peak()
    if not out.isfinite().all():
        raise ArithmeticError("Nonfinite scores")
    return {
        "mode": mode,
        "count": count,
        "digest": key,
        "scoreHash": digest(out),
        "warmNs": ns[:WARM],
        "batchNs": ns[WARM:],
        "totalNs": elapsed,
        "startPeak": ready,
        "warmPeak": warm,
        "peak": end,
        "carryBytes": size,
    }


def measure():
    rows = []
    for count, repeat, mode in order():
        data = subprocess.check_output(
            [sys.executable, __file__, "trial", str(count), mode], text=True
        )
        rows.append(dict(json.loads(data), repeat=repeat))
    return {
        "rows": rows,
        "machine": platform.machine(),
        "torch": str(torch.__version__),
    }


def stats(row):
    ns = row["batchNs"]
    elapsed = row["totalNs"]
    if (
        len(ns) != STEPS
        or len(row["warmNs"]) != WARM
        or min(ns + row["warmNs"]) <= 0
        or sum(ns) > elapsed
        or not 0 < row["startPeak"] <= row["warmPeak"] <= row["peak"]
    ):
        raise ValueError("Invalid trace")
    return {
        "ms": elapsed / 1e6,
        "medianMs": median(ns) / 1e6,
        "p95Ms": sorted(ns)[(95 * len(ns) + 99) // 100 - 1] / 1e6,
        "usPerRead": elapsed / 1e3 / STEPS / (1 + 3 * row["count"]) / BATCH,
        "peak": row["peak"],
        "extra": row["peak"] - row["startPeak"],
        "carryBytes": row["carryBytes"],
    }


def compare(left, right):
    if len(left) != 3 or len(right) != 3:
        raise ValueError("Missing repetitions")
    wins = {
        k: sum(r[k] < l[k] for l, r in zip(left, right, strict=True)) for k in METRICS
    }
    return {"wins": wins, "pass": all(u == 3 for u in wins.values())}


def references(net, head, data):
    oracle = Dory(net.c, net.w, recurrent)
    pair = []
    for prefix, logits, table in data:
        x, y = logits.sigmoid().unbind(1)
        mass = torch.einsum(
            "bi,bj->bij", torch.stack((1 - x, x), 1), torch.stack((1 - y, y), 1)
        ).flatten(1)
        values = []
        for sign in (1, -1):
            tab = table.clone()
            tab[:, 3] *= sign
            written = torch.cat((mass, mass * tab), 1)
            h = last_value(oracle, prefix, written)
            h = torch.cat((torch.ones_like(h[:, :1]), h), 1)
            direct = torch.einsum("bi,bi->b", tab, mass)
            values.append(
                torch.stack(((h / h.norm(dim=1, keepdim=True)) @ head, direct))
            )
        pair.append(torch.stack(values))
    return torch.stack(pair)


@torch.inference_mode()
def check(data):
    jobs = data["rows"]
    if [(r["count"], r["repeat"], r["mode"]) for r in jobs] != list(order()):
        raise ValueError("Unexpected trial order")
    net, head, batches, key = inputs()
    oracle = references(net, head, batches)
    results = {}
    for count in CASES:
        records = {}
        for mode in MODES:
            steps = 3 * count + 1
            out = torch.empty((4, steps, BATCH), dtype=torch.float64)
            for i, batch in enumerate(batches):
                size = series(net, head, batch, mode, count, out[i])
            reference = oracle[:, torch.arange(steps) % 2, int(mode == "direct")]
            error = float((out - reference).abs().max())
            if not (error <= 1e-9 and torch.equal(out > 0, reference > 0)):
                raise ArithmeticError("Reference mismatch")
            if count and not torch.equal(out[:, 2:], out[:, :-2]):
                raise ArithmeticError("Withdrawal or reinstatement failed")
            actual = digest([*out[:WARM], *out.repeat(STEPS // 4, 1, 1)])
            rows = []
            for row in jobs:
                if row["count"] != count or row["mode"] != mode:
                    continue
                if (
                    row["digest"] != key
                    or row["scoreHash"] != actual
                    or row["carryBytes"] != size
                ):
                    raise ArithmeticError("Digest or retained size mismatch")
                rows.append(stats(row))
            records[mode] = {
                "rows": rows,
                "error": error,
                "signs": out.numel(),
                "carryBytes": size,
            }
        results[str(count)] = {
            "records": records,
            "cacheVsFull": compare(records["full"]["rows"], records["cache"]["rows"]),
            "cacheVsDirect": compare(
                records["direct"]["rows"], records["cache"]["rows"]
            ),
        }
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sys.argv[1] == "trial":
        result = trial(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "measure":
        result = measure()
    elif sys.argv[1] == "check":
        result = check(json.loads(Path(sys.argv[2]).read_text()))
    else:
        raise ValueError("Unknown command")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
