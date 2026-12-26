"""COAMING: two final alternatives for a synchronized 11-cell revision.

Only a fixed readout and a single common flip support this two-entry index.
Logical carry counts live tensor payloads between requests. The measured RSS
also includes temporaries, common benchmark inputs and the output log.
"""

import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import rtm_repair_memodaydory_cranse as base
import rtm_repair_memodaydory_cranse_cache as cache
import torch
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_wake import fixture

SEED = 1502101
BATCH, WARM, STEPS = base.BATCH, base.WARM, base.STEPS
CASES = (0, 1, 16)
MODES = ("full", "cache", "eager", "lazy", "direct", "directEager", "directLazy")


def order():
    for count in CASES:
        for repeat, skip in enumerate((0, 2, 4), 1):
            for mode in MODES[skip:] + MODES[:skip]:
                yield count, repeat, mode


def inputs():
    """Use CRANSE input shapes with a new fixture and generator."""
    cfg, weights, _ = fixture(SEED)
    net = Dory(cfg, weights, parallel)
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
    key = base.digest([*weights.values(), head, *(z for batch in data for z in batch)])
    return net, head, data, key


def _build(net, state, mass, table, head, direct):
    signed = mass * table
    if direct:
        return (signed.sum(1),)
    hidden = cache.finish(net, state, torch.cat((mass, signed), 1))
    return (hidden, base.read(hidden, head))


def _bytes(table, choices, state, mass):
    fields = [table, *(t for pair in choices for t in pair)]
    if mass is not None:
        fields.extend((*state, mass))
    return sum(t.numel() * t.element_size() for t in fields)


def series(net, head, batch, mode, count, out, *, inspect=None):
    """Return initial, final and maximum logical carry at response boundaries."""
    if mode not in MODES or count not in CASES:
        raise ValueError("Unregistered case")
    if mode in base.MODES:
        size = base.series(net, head, batch, mode, count, out)
        return size, size, size

    prefix, logits, initial = batch
    direct = mode.startswith("direct")
    table = initial.clone()
    mass = base.masses(logits)
    state = () if direct else cache.prepare(net, prefix)
    choices = [_build(net, state, mass, table, head, direct)]
    if mode in ("eager", "directEager"):
        table[:, 3].neg_()
        choices.append(_build(net, state, mass, table, head, direct))
        table[:, 3].neg_()
        state, mass = (), None
    out[0].copy_(choices[0][-1])
    first = _bytes(table, choices, state, mass)
    for i in range(1, 3 * count + 1):
        table[:, 3].neg_()
        if i == 1 and len(choices) == 1:
            choices.append(_build(net, state, mass, table, head, direct))
            state, mass = (), None
        out[i].copy_(choices[i % 2][-1])
    if inspect is not None:  # Used only in the independent check process.
        inspect.extend(choices)
    final = _bytes(table, choices, state, mass)
    return first, final, max(first, final)


@torch.inference_mode()
def trial(count, mode):
    if sys.platform != "darwin" or count not in CASES or mode not in MODES:
        raise ValueError("Unregistered job or incompatible RSS units")
    net, head, data, key = inputs()
    out = torch.empty((WARM + STEPS, 3 * count + 1, BATCH), dtype=torch.float64)
    ns = [0] * (WARM + STEPS)
    ready = base.peak()
    for i in range(WARM + STEPS):
        if i == WARM:
            warm = base.peak()
            start = perf_counter_ns()
        before = perf_counter_ns()
        index = i if i < WARM else (i - WARM) % 4
        first, final, maximum = series(net, head, data[index], mode, count, out[i])
        ns[i] = perf_counter_ns() - before
    elapsed = perf_counter_ns() - start
    end = base.peak()
    if not out.isfinite().all():
        raise ArithmeticError("Nonfinite scores")
    return {
        "mode": mode,
        "count": count,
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


def _states(net, batch):
    """Both possible states, even if the lazy path never requests the second."""
    prefix, logits, table = batch
    x, y = logits.sigmoid().unbind(1)
    probs = torch.einsum(
        "bi,bj->bij", torch.stack((1 - x, x), 1), torch.stack((1 - y, y), 1)
    ).flatten(1)
    result = []
    for sign in (1, -1):
        tab = table.clone()
        tab[:, 3] *= sign
        code = torch.cat((probs, probs * tab), 1)
        result.append(base.last_value(net, prefix, code))
    return torch.stack(result)


def _error(actual, expected, signs=False):
    error = float((actual - expected).abs().max())
    if not error <= 1e-9 or (signs and not torch.equal(actual > 0, expected > 0)):
        raise ArithmeticError("Reference mismatch")
    return error


def _replay(net, head, batch, mode, count, out, states, scores):
    choices = []
    sizes = series(net, head, batch, mode, count, out, inspect=choices)
    direct = mode.startswith("direct")
    reference = scores[torch.arange(len(out)) % 2, int(direct)]
    error = _error(out, reference, signs=True)
    if count and not torch.equal(out[2:], out[:-2]):
        raise ArithmeticError("Withdrawal or reinstatement failed")
    if mode in ("full", "cache"):
        prefix, logits, initial = batch
        mass = base.masses(logits)
        prepared = cache.prepare(net, prefix) if mode == "cache" else ()
        for i in range(2 if count else 1):
            table = initial.clone()
            if i:
                table[:, 3].neg_()
            code = torch.cat((mass, mass * table), 1)
            hidden = (
                cache.finish(net, prepared, code)
                if mode == "cache"
                else base.last_value(net, prefix, code)
            )
            choices.append((hidden, base.read(hidden, head)))
    if mode not in base.MODES:
        expected = 2 if count or mode in ("eager", "directEager") else 1
        if len(choices) != expected:
            raise ArithmeticError("Unexpected number of alternatives")
    hidden_error = None if direct else 0.0
    for i, choice in enumerate(choices):
        if not direct:
            hidden_error = max(hidden_error, _error(choice[0], states[i]))
        error = max(error, _error(choice[-1], scores[i, int(direct)], signs=True))
    return sizes, error, hidden_error


def _comparisons(records):
    results = {}
    for left in MODES:
        for right in MODES:
            if left == right:
                continue
            comparison = base.compare(records[right]["rows"], records[left]["rows"])
            comparison["timePass"] = all(
                comparison["wins"][key] == 3 for key in ("ms", "p95Ms")
            )
            results[left + "Vs" + right[0].upper() + right[1:]] = comparison
    return results


@torch.inference_mode()
def check(data):
    jobs = data["rows"]
    if [(r["count"], r["repeat"], r["mode"]) for r in jobs] != list(order()):
        raise ValueError("Unexpected trial order")
    net, head, batches, key = inputs()
    scores = base.references(net, head, batches)
    oracle = Dory(net.c, net.w, recurrent)
    states = [_states(oracle, batch) for batch in batches]
    results = {}
    for count in CASES:
        records = {}
        for mode in MODES:
            out = torch.empty((4, 3 * count + 1, BATCH), dtype=torch.float64)
            checks = [
                _replay(net, head, batch, mode, count, out[i], states[i], scores[i])
                for i, batch in enumerate(batches)
            ]
            if len({item[0] for item in checks}) != 1:
                raise ArithmeticError("Inconsistent carry")
            first, final, maximum = checks[0][0]
            carry = {
                "firstCarryBytes": first,
                "carryBytes": final,
                "maxCarryBytes": maximum,
            }
            actual = base.digest([*out[:WARM], *out.repeat(STEPS // 4, 1, 1)])
            rows = []
            for row in jobs:
                if row["count"] != count or row["mode"] != mode:
                    continue
                if (
                    row["digest"] != key
                    or row["scoreHash"] != actual
                    or any(row[k] != v for k, v in carry.items())
                ):
                    raise ArithmeticError("Digest or retained size mismatch")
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
        results[str(count)] = {"records": records, **_comparisons(records)}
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
