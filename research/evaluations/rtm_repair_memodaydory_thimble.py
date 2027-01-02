"""THIMBLE. Fixed affine heads on raw and layer-zero relation contrasts.

The two table alternatives are constructed lazily. All methods reuse the
score. Only the methods emitting hidden states also retain those states.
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

SEED = 1512101
BATCH, WARM, STEPS = base.BATCH, base.WARM, base.STEPS
MODES = ("plus", "serial", "packed", "joint", "folded", "raw", "rawFold", "direct")
PACKED = ("packed", "joint", "folded")
HIDDEN = ("plus", "serial", "packed", "joint")
PAIRS = (("packed", "serial"), ("folded", "joint"), ("rawFold", "raw"))


def order():
    for repeat, skip in enumerate((0, 3, 6), 1):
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


def _prepare(net, prefix, mode):
    if mode not in HIDDEN and mode != "folded":
        return ()
    state = cache.prepare(net, prefix)
    if mode in PACKED:
        # Duplicate once for + and - slots, including the copies in live payload.
        return cache.Cache(*(torch.cat((z, z), 0) for z in state))
    return state


def _build(net, head, mode, state, mass, table, audit):
    s = mass * table
    if mode == "direct":
        return (s.sum(1),)
    if mode == "rawFold":
        return (head[0] + s @ head[5:9],)
    if mode == "raw":
        dx = torch.cat((torch.zeros_like(s), s), 1)
        return (head[0] + dx @ head[1:9],)

    x = torch.cat((mass, s), 1)
    if mode == "plus":
        hidden = cache.finish(net, state, x)
        if audit is not None:
            audit.append((hidden,))
        return hidden, head[0] + hidden @ head[9:]
    opposite = torch.cat((mass, -s), 1)
    if mode == "serial":
        pos = cache.finish(net, state, x)
        neg = cache.finish(net, state, opposite)
    else:
        both = cache.finish(net, state, torch.cat((x, opposite), 0))
        pos, neg = both.chunk(2, 0)
    if audit is not None:
        audit.append((pos, neg))
    if mode == "folded":
        return (head[0] + s @ head[5:9] + (pos @ head[9:] - neg @ head[9:]) * 0.5,)
    delta = (pos - neg) * 0.5
    if mode == "joint":
        both = torch.cat((torch.zeros_like(s), s, delta), 1)
        return delta, head[0] + both @ head[1:]
    return delta, head[0] + delta @ head[9:]


def _bytes(*items):
    return sum(t.numel() * t.element_size() for t in items)


def series(net, head, batch, mode, out, *, inspect=None):
    """Measure logical carry immediately after responses, excluding common inputs."""
    if mode not in MODES:
        raise ValueError("Unregistered mode")
    prefix, logits, initial = batch
    table = initial.clone()
    mass = base.masses(logits)
    state = _prepare(net, prefix, mode)
    audit = [] if inspect is not None else None
    choices = [_build(net, head, mode, state, mass, table, audit)]
    out[0].copy_(choices[0][-1])
    first = _bytes(table, mass, *state, *choices[0])
    table[:, 3].neg_()
    choices.append(_build(net, head, mode, state, mass, table, audit))
    del mass, state
    out[1].copy_(choices[1][-1])
    final = _bytes(table, *choices[0], *choices[1])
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


def references(net, head, batch):
    """Independent full recurrence, explicit differences and affine products."""
    oracle = Dory(net.c, net.w, recurrent)
    prefix, logits, initial = batch
    x, y = logits.sigmoid().unbind(1)
    p = torch.einsum(
        "bi,bj->bij", torch.stack((1 - x, x), 1), torch.stack((1 - y, y), 1)
    ).flatten(1)

    def score(values, weight):
        return (values * weight).sum(1) + head[0]

    result = []
    for flip in (1, -1):
        table = initial.clone()
        table[:, 3] *= flip
        xp = torch.cat((p, p * table), 1)
        xm = torch.cat((p, p * (-table)), 1)
        hp = base.last_value(oracle, prefix, xp)
        hm = base.last_value(oracle, prefix, xm)
        dx, dh = (xp - xm) / 2, (hp - hm) / 2
        joint = score(torch.cat((dx, dh), 1), head[1:])
        raw = score(dx, head[1:9])
        delta = score(dh, head[9:])
        scores = {
            "plus": score(hp, head[9:]),
            "serial": delta,
            "packed": delta,
            "joint": joint,
            "folded": joint,
            "raw": raw,
            "rawFold": raw,
            "direct": torch.einsum("bi,bi->b", table, p),
        }
        result.append((hp, hm, dh, scores))
    return result


def _error(actual, expected, *, signs=False):
    error = float((actual - expected).abs().max())
    if not error <= 1e-9 or (signs and not torch.equal(actual > 0, expected > 0)):
        raise ArithmeticError("Reference mismatch")
    return error


def _replay(net, head, batch, mode, out, ref):
    audit = {}
    sizes = series(net, head, batch, mode, out, inspect=audit)
    expected = torch.stack([entry[-1][mode] for entry in ref] * 2)
    error = _error(out, expected, signs=True)
    if not torch.equal(out[2:], out[:2]):
        raise ArithmeticError("Withdrawal or reinstatement failed")
    state_error = None
    if mode in HIDDEN or mode == "folded":
        state_error = 0.0
        for choice, pair, (hp, hm, dh, _) in zip(
            audit["choices"], audit["audit"], ref, strict=True
        ):
            if mode in HIDDEN:
                state_error = max(
                    state_error, _error(choice[0], hp if mode == "plus" else dh)
                )
            wanted = (hp,) if mode == "plus" else (hp, hm)
            for actual, target in zip(pair, wanted, strict=True):
                state_error = max(state_error, _error(actual, target))
    return sizes, error, state_error


def comparisons(records, outputs):
    result = {}
    for left, right in PAIRS:
        comparison = base.compare(records[right]["rows"], records[left]["rows"])
        comparison["timePass"] = all(
            comparison["wins"][k] == 3 for k in ("ms", "p95Ms")
        )
        comparison["error"] = _error(outputs[left], outputs[right], signs=True)
        result[left + "Vs" + right[0].upper() + right[1:]] = comparison
    return result


@torch.inference_mode()
def check(data):
    jobs = data["rows"]
    if [(r["repeat"], r["mode"]) for r in jobs] != list(order()):
        raise ValueError("Unexpected trial order")
    net, head, batches, key = inputs()
    refs = [references(net, head, batch) for batch in batches]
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
