"""PENNANT. Test the decay solver in two synthetic layers.

The saved measurement uses no external model weights. Shapes, parameter
distributions and routing follow BATTEN, with new independent seeds.
"""

import hashlib
import json
import math
import platform
import resource
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import torch
from rtm_repair_memodaydory_batten import Pooled, score
from rtm_repair_memodaydory_gasket_ops import _block, _scales, solve
from rtm_repair_memodaydory_model import Dory, recurrent

MODES = ("baseline", "shared", "chunk", "adaptive")
SEEDS = {"ordinary": 1474101, "weak": 1474102}
STEPS = 24


def inputs(case):
    rng = torch.Generator().manual_seed(SEEDS[case])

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
    if case == "weak":
        w[k + "A_log"] -= math.log(8)
    params = [noise(2, 512, 4), noise(512, 3), noise(1024)]
    data = [noise(4, 64, 512) for _ in range(4)]
    digest = hashlib.sha256()
    for x in [*w.values(), *params, *data]:
        digest.update(memoryview(x.numpy()))
    return cfg, w, params, data, digest.hexdigest()


def planning(g):
    if not bool(torch.isfinite(g).all()) or bool((g > 0).any()) or g.size(1) < 1:
        raise ValueError("Expected a nonempty sequence with nonpositive log decays")
    blocks = []

    def visit(i, j):
        span = slice(i, j)
        scalars = _scales(g[:, span])
        if scalars is None:
            mid = (i + j) // 2
            visit(i, mid)
            visit(mid, j)
        else:
            blocks.append((span, scalars))

    visit(0, g.size(1))
    return blocks


def adaptive(q, k, v, log_g, beta):
    blocks = planning(log_g)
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


def solver(mode):
    if mode == "adaptive":
        return adaptive
    if mode not in MODES:
        raise ValueError("Unexpected solver")
    return lambda *args: solve(mode, *args)


def order():
    for case in SEEDS:
        for r, modes in enumerate((MODES, MODES[::-1], MODES[2:] + MODES[:2]), 1):
            for name in modes:
                yield case, r, name


@torch.inference_mode()
def trial(case, mode):
    if sys.platform != "darwin":
        raise ValueError("Darwin byte units needed")
    cfg, w, params, data, digest = inputs(case)
    net = Pooled(cfg, w, solver(mode))
    values = torch.empty(STEPS, 4)
    ns = []
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for x in data[:2]:
        score(net, "fold", x, params)
    start = perf_counter_ns()
    for i in range(STEPS):
        t = perf_counter_ns()
        values[i] = score(net, "fold", data[i % 4], params)
        ns.append(perf_counter_ns() - t)
    total = perf_counter_ns() - start
    end = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite scores")
    return {
        "case": case,
        "mode": mode,
        "startPeak": before,
        "peak": end,
        "batchNs": ns,
        "totalNs": total,
        "scores": values.tolist(),
        "digest": digest,
    }


def measure():
    rows = []
    for case, r, mode in order():
        value = subprocess.check_output(
            [sys.executable, __file__, "trial", case, mode], text=True
        )
        rows.append(dict(json.loads(value), repeat=r))
    return {
        "runs": rows,
        "machine": platform.machine(),
        "torch": str(torch.__version__),
    }


def stats(row):
    ns = row["batchNs"]
    if (
        len(ns) != STEPS
        or min(ns) <= 0
        or sum(ns) > row["totalNs"]
        or not 0 < row["startPeak"] <= row["peak"]
    ):
        raise ValueError("Invalid measurement")
    return {
        "ms": row["totalNs"] / 1e6,
        "medianMs": statistics.median(ns) / 1e6,
        "p95Ms": sorted(ns)[math.ceil(0.95 * STEPS) - 1] / 1e6,
        "usPerRead": row["totalNs"] / (1000 * STEPS * 4),
        "peak": row["peak"],
        "extra": row["peak"] - row["startPeak"],
    }


def partition(mode, g):
    """Count calls to the original kernel after timing, on identical decays."""
    if mode == "baseline":
        return [g.size(1)], False
    if mode == "adaptive":
        return [s.stop - s.start for s, _ in planning(g)], False
    width = 32 if mode == "chunk" else g.size(1)
    spans = g.split(width, dim=1)
    if any(_scales(h) is None for h in spans):
        return [g.size(1)], True
    return [h.size(1) for h in spans], False


@torch.inference_mode()
def audit(case, runs):
    cfg, w, params, data, digest = inputs(case)
    ref = Dory(cfg, {k: a.double() for k, a in w.items()}, recurrent)
    oracle = torch.stack([score(ref, "full", x, params, True) for x in data])
    records = {}
    for mode in MODES:
        lengths = []

        def traced(q, k, v, log_g, beta, mode=mode, lengths=lengths):
            lengths.append(partition(mode, log_g))
            return solver(mode)(q, k, v, log_g, beta)

        net = Pooled(cfg, w, traced)
        predicted = torch.stack([score(net, "fold", x, params) for x in data])
        if len(lengths) != 4 or not torch.isfinite(predicted).all():
            raise ValueError("Unexpected attention calls")
        items = []
        for row in runs:
            if row["case"] != case or row["mode"] != mode:
                continue
            if (
                row["digest"] != digest
                or row["scores"] != predicted.repeat(STEPS // 4, 1).tolist()
            ):
                raise ArithmeticError("Synthetic replay failed")
            items.append(stats(row))
        err = (oracle - predicted.double()).abs().max().item()
        hits = int(((oracle > 0) == (predicted > 0)).sum())
        records[mode] = {
            "lengths": [s for s, _ in lengths],
            "fallbacks": sum(skip for _, skip in lengths),
            "error": err,
            "matches": hits,
            "accurate": err <= 1e-4 and hits == oracle.numel(),
            "rows": items,
        }
    for mode in MODES[1:]:
        ref = records["baseline"]
        entry = records[mode]
        pairs = list(zip(ref["rows"], entry["rows"], strict=True))
        wins = {k: sum(b[k] < a[k] for a, b in pairs) for k in ("ms", "peak", "extra")}
        entry["wins"] = wins
        entry["pass"] = (
            ref["accurate"] and entry["accurate"] and all(v == 3 for v in wins.values())
        )
    return records


def check(data):
    rows = data["runs"]
    if [(r["case"], r["repeat"], r["mode"]) for r in rows] != list(order()):
        raise ValueError("Unexpected timing order")
    result = {case: audit(case, rows) for case in SEEDS}
    return {
        "results": result,
        "pass": {m: all(a[m]["pass"] for a in result.values()) for m in MODES[1:]},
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
