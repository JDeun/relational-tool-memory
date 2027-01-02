"""TAFFRAIL. Trace process high water marks through three synthetic execution paths.

Only measure launches fresh processes. Check regenerates scores independently
and compares them to the sequential, unpooled FP64 oracle from PENNANT.
"""

import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import rtm_repair_memodaydory_batten as bt
import rtm_repair_memodaydory_pennant as pennant
import torch
from rtm_repair_memodaydory_gasket_ops import _block, _scales
from rtm_repair_memodaydory_model import Dory, recurrent

CASES = ("1482101", "1482102")
MODES = ("baseline", "adaptive", "tiled")
STAGES = ("route", "write", "mlp", "attentionAndProjection", "read")
METRICS = ("ms", "peak", "extra")
WARM = 2
STEPS = 24
TILE = 16


# Same construction and draw order as PENNANT's ordinary initialization.
# Neither seed changes the distributions or rescales A_log.
def inputs(case):
    rng = torch.Generator().manual_seed(int(case))

    def noise(*shape):
        return torch.randn(*shape, dtype=torch.float32, generator=rng)

    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "n_input_layers": 3,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "rms_norm_eps": 1e-5,
        "layer_types": ["linear_attention", "mlp", "linear_attention"],
        "linear_num_householder": 3,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
    }
    w = {
        "model.layers.1.norm.weight": 1 + noise(512) / 10,
        "model.layers.2.norm.weight": 1 + noise(512) / 10,
    }
    w["model.layers.1.mixer.up_proj.weight"] = noise(1536, 512) / math.sqrt(512)
    w["model.layers.1.mixer.down_proj.weight"] = noise(512, 1536) / math.sqrt(1536)
    k = "model.layers.2.mixer."
    for tag, n in zip(
        ("v", "k", "q", "a", "b", "z", "out"),
        (1536, 768, 256, 8, 24, 512, 512),
        strict=True,
    ):
        w[k + tag + "_proj.weight"] = noise(n, 512) / math.sqrt(512)
    w[k + "conv1d.weight"] = noise(2560, 1, 4) * 0.5
    w[k + "A_log"] = noise(8) * 0.1
    w[k + "dt_bias"] = noise(8)
    w[k + "norm.weight"] = 1 + noise(512) / 10
    params = [noise(2, 512, 4), noise(512, 3), noise(1024)]
    data = [noise(4, 64, 512) for _ in range(4)]
    digest = hashlib.sha256()
    for x in [*w.values(), *params, *data]:
        digest.update(memoryview(x.numpy()))
    return cfg, w, params, data, digest.hexdigest()


def order():
    for case in CASES:
        for offset in range(len(MODES)):
            for mode in MODES[offset:] + MODES[:offset]:
                yield case, offset + 1, mode


def _plan(g):
    """PENNANT left-to-right bisection without a recursive closure retaining g."""
    if not torch.isfinite(g).all() or (g > 0).any() or g.size(1) < 1:
        raise ValueError("Expected nonempty nonpositive log decays")
    stack = [(0, g.size(1))]
    blocks = []
    while stack:
        i, j = stack.pop()
        span = slice(i, j)
        scales = _scales(g[:, span])
        if scales is None:
            mid = (i + j) // 2
            stack.extend(((mid, j), (i, mid)))
        else:
            blocks.append((span, scales))
    return blocks


def _adaptive(q, k, v, log_g, beta):
    blocks = _plan(log_g)
    state = None
    pieces = []
    for span, scales in blocks:
        value, state = _block(
            q[:, span],
            k[:, span],
            v[:, span],
            log_g[:, span],
            beta[:, span],
            scales,
            True,
            state,
            span.stop < q.size(1),
        )
        pieces.append(value)
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, 1)


def _kernel(mode):
    if mode not in MODES:
        raise ValueError("Unknown execution path")
    return pennant.solver("baseline") if mode == "baseline" else _adaptive


def mlp(net, state, tiled):
    if not tiled:
        return net.layer(state, 1)
    # Only layer 1 is token-local. Keep a single output and one tile.
    out = torch.empty_like(state)
    for i in range(0, state.size(1), TILE):
        sl = slice(i, i + TILE)
        out[:, sl].copy_(net.layer(state[:, sl], 1))
    return out


def _path(net, mode, x, params, dest, mark):
    q, v, head = params
    p, pool, slots = bt.route(x, q, v)
    mark(0)
    skip = torch.arange(len(x)) % 2 == 0
    state = bt.exchange(x, p, pool, slots, bt.unit(v[:, 0]), skip)[0]
    del p, slots, skip
    mark(1)
    h = mlp(net, state, mode == "tiled")
    del state
    mark(2)
    # Pooled.terminal temporarily attaches the pool to the model object.
    result = net.terminal(h, pool)
    del net.pool, h, pool
    mark(3)
    dest.copy_(bt.unit(result.flatten(1)) @ head)
    del result
    mark(4)


@torch.inference_mode()
def trial(case, mode):
    if sys.platform != "darwin" or case not in CASES:
        raise ValueError("Expected a registered case and Darwin byte units")
    cfg, w, params, data, digest = inputs(case)
    net = bt.Pooled(cfg, w, _kernel(mode))
    # Preallocate bookkeeping, including separate score slots for warmup.
    values = torch.empty((WARM + STEPS, 4), dtype=torch.float32)
    ns = [[0] * len(STAGES) for _ in range(WARM + STEPS)]
    peaks = [[0] * len(STAGES) for _ in range(WARM + STEPS)]
    elapsed = [0] * (WARM + STEPS)

    def mark(j):
        nonlocal last
        peaks[i][j] = bt.peak()
        now = perf_counter_ns()
        ns[i][j] = now - last
        last = now

    ready = bt.peak()
    for i in range(WARM + STEPS):
        if i == WARM:
            start = perf_counter_ns()
        before = last = perf_counter_ns()
        _path(
            net, mode, data[i if i < WARM else (i - WARM) % 4], params, values[i], mark
        )
        elapsed[i] = perf_counter_ns() - before
    total = perf_counter_ns() - start
    end = bt.peak()
    if not torch.isfinite(values).all():
        raise ArithmeticError("Nonfinite trial scores")
    return {
        "case": case,
        "mode": mode,
        "digest": digest,
        "startPeak": ready,
        "peak": end,
        "stagePeaks": peaks,
        "stageNs": ns,
        "warmNs": elapsed[:WARM],
        "batchNs": elapsed[WARM:],
        "totalNs": total,
        "warmScores": values[:WARM].tolist(),
        "scores": values[WARM:].tolist(),
    }


def measure():
    rows = []
    for case, repeat, mode in order():
        raw = subprocess.check_output(
            [sys.executable, __file__, "trial", case, mode], text=True
        )
        rows.append(dict(json.loads(raw), repeat=repeat))
    return {
        "runs": rows,
        "stages": STAGES,
        "machine": platform.machine(),
        "torch": str(torch.__version__),
    }


def stats(row):
    """A boundary first observing a high water mark need not own the allocation."""
    result = pennant.stats(row)
    warm = row["warmNs"]
    if len(warm) != WARM or min(warm) <= 0:
        raise ValueError("Missing warmup")
    total = [0] * len(STAGES)
    gain = [0] * len(STAGES)
    prev = row["startPeak"]
    final = row["peak"]
    first = ("ready", 0, "ready") if prev == final else None
    for i, (ns, peaks, elapsed) in enumerate(
        zip(row["stageNs"], row["stagePeaks"], warm + row["batchNs"], strict=True)
    ):
        if (
            len(ns) != len(STAGES)
            or len(peaks) != len(STAGES)
            or min(ns) <= 0
            or sum(ns) > elapsed
        ):
            raise ValueError("Invalid stage timing")
        for j, high in enumerate(peaks):
            if not prev <= high <= final:
                raise ValueError("Nonmonotone peak")
            gain[j] += high - prev
            prev = high
            if i >= WARM:
                total[j] += ns[j]
            if first is None and high == final:
                first = (
                    ("warmup", i + 1, STAGES[j])
                    if i < WARM
                    else ("measured", i - WARM + 1, STAGES[j])
                )
    phase, batch, stage = first or ("end", STEPS, "end")
    result.update(
        stageMs={k: v / 1e6 for k, v in zip(STAGES, total, strict=True)},
        observedPeakIncreases=dict(zip(STAGES, gain, strict=True)),
        startPeak=row["startPeak"],
        endIncrease=final - prev,
        warmPeak=row["stagePeaks"][WARM - 1][-1],
        postWarmIncrease=final - row["stagePeaks"][WARM - 1][-1],
        firstPeak={"phase": phase, "batch": batch, "stage": stage},
        beforeAttentionInBatch=stage in ("ready", "route", "write", "mlp"),
        reachedByWarmup=phase in ("ready", "warmup"),
    )
    return result


def compare(left, right):
    pairs = list(zip(left["rows"], right["rows"], strict=True))
    if len(pairs) != 3:
        raise ValueError("Expected three paired trials")
    deltas = [{k: b[k] - a[k] for k in METRICS} for a, b in pairs]
    wins = {k: sum(delta[k] < 0 for delta in deltas) for k in METRICS}
    return {
        "delta": deltas,
        "wins": wins,
        "pass": left["accurate"]
        and right["accurate"]
        and all(v == 3 for v in wins.values()),
    }


@torch.inference_mode()
def audit(case, rows):
    cfg, w, params, data, digest = inputs(case)
    oracle = Dory(cfg, {k: z.double() for k, z in w.items()}, recurrent)
    reference = torch.stack([bt.score(oracle, "full", x, params, True) for x in data])
    if not torch.isfinite(reference).all():
        raise ArithmeticError("Nonfinite reference")
    records = {}
    for mode in MODES:
        net = bt.Pooled(cfg, w, _kernel(mode))
        values = torch.empty((len(data), 4), dtype=torch.float32)
        for i, x in enumerate(data):
            _path(net, mode, x, params, values[i], lambda _j: None)
        if not torch.isfinite(values).all():
            raise ArithmeticError("Invalid replay")
        items = []
        for row in rows:
            if row["mode"] != mode or row["case"] != case:
                continue
            if (
                row["digest"] != digest
                or row["warmScores"] != values[:WARM].tolist()
                or row["scores"] != values.repeat(STEPS // len(data), 1).tolist()
            ):
                raise ArithmeticError("Input or score replay failed")
            items.append(stats(row))
        error = float((values.double() - reference).abs().max())
        matches = int(((values > 0) == (reference > 0)).sum())
        records[mode] = {
            "rows": items,
            "error": error,
            "matches": matches,
            "accurate": error <= 1e-4 and matches == reference.numel(),
        }
        if mode != "baseline":
            records[mode].update(compare(records["baseline"], records[mode]))
    records["tiled"]["vsAdaptive"] = compare(records["adaptive"], records["tiled"])
    return records


def check(data):
    rows = data["runs"]
    if [(r["case"], r["repeat"], r["mode"]) for r in rows] != list(order()) or tuple(
        data.get("stages", ())
    ) != STAGES:
        raise ValueError("Unexpected trial order or trace columns")
    result = {case: audit(case, rows) for case in CASES}
    return {
        "results": result,
        "pass": {m: all(r[m]["pass"] for r in result.values()) for m in MODES[1:]},
        "tiledVsAdaptive": all(
            r["tiled"]["vsAdaptive"]["pass"] for r in result.values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sys.argv[1] == "trial":
        report = trial(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "measure":
        report = measure()
    elif sys.argv[1] == "check":
        report = check(json.loads(Path(sys.argv[2]).read_text()))
    else:
        raise ValueError("Unknown command")
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
