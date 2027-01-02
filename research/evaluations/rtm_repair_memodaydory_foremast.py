"""FOREMAST. Compare causal convolution storage on fresh synthetic inputs.

Use the same adaptive state solve, MLP, two-row projection, stage counters
and score oracle in all trials. Only the terminal convolution path varies.
"""

import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import rtm_repair_memodaydory_batten as bt
import rtm_repair_memodaydory_taffrail as rail
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory, recurrent

CASES = ("1484101", "1484102")
MODES = ("adaptive", "accumulated", "separate")
WARM = rail.WARM
STEPS = rail.STEPS
STAGES = rail.STAGES


def order():
    for case in CASES:
        for offset in range(len(MODES)):
            for mode in MODES[offset:] + MODES[:offset]:
                yield case, offset + 1, mode


def accumulate(x, kernel):
    """Depthwise causal cross-correlation with implicit zero left padding.

    kernel[:, -1] multiplies the current position. Use the original
    oldest-to-newest order, never a cyclic shift between rows.
    """
    if (
        x.ndim != 3
        or kernel.ndim != 2
        or x.size(2) != kernel.size(0)
        or not kernel.size(1)
    ):
        raise ValueError("Expected [batch,time,channels] and [channels,width]")
    out = torch.zeros_like(x)
    t = x.size(1)
    for lag in reversed(range(min(t, kernel.size(1)))):
        out[:, lag:].addcmul_(x[:, : t - lag], kernel[:, -1 - lag])
    return out


class Lagged(bt.Pooled):
    def __init__(self, cfg, weights, separate):
        super().__init__(cfg, weights, rail._adaptive)
        self.separate = separate

    def _channels(self, x, path, sizes):
        kernel = self.w[path + "conv1d.weight"][:, 0]
        if self.separate:
            # Finish each stream before projecting the next. Only the
            # activated results survive until the common attention solve.
            return tuple(
                F.silu(accumulate(self.linear(path + tag + "_proj", x), taps))
                for tag, taps in zip("vkq", kernel.split(sizes), strict=True)
            )
        packed = torch.cat(
            [self.linear(path + tag + "_proj", x) for tag in "vkq"], dim=-1
        )
        return F.silu(accumulate(packed, kernel)).split(sizes, dim=-1)

    def mix(self, x, path, kind):
        if kind != "linear_attention":
            return super().mix(x, path, kind)
        c = self.c
        b, t, _ = x.shape
        m = c["linear_num_householder"]
        n, f = c["linear_num_value_heads"], c["linear_value_head_dim"]
        h, d = c["linear_num_key_heads"], c["linear_key_head_dim"]
        v, k, q = self._channels(x, path, (m * n * f, m * h * d, h * d))
        rate = self.w[path + "A_log"].exp()
        decay = -rate * F.softplus(
            self.linear(path + "a_proj", x) + self.w[path + "dt_bias"]
        )
        beta = torch.sigmoid(self.linear(path + "b_proj", x)).reshape(b, t, m, n)
        out = self.gdp(
            q.reshape(b, t, h, d),
            k.reshape(b, t, m, h, d),
            v.reshape(b, t, m, n, f),
            decay,
            beta,
        )
        gated = out.reshape(b, t, n * f) * F.silu(self.linear(path + "z_proj", x))
        grouped = self.norm(gated.reshape(b, t, h, -1)).reshape(b, t, n * f)
        return self.linear(path + "out_proj", grouped * self.w[path + "norm.weight"])


def network(cfg, w, mode):
    if mode not in MODES:
        raise ValueError("Unknown convolution path")
    if mode == "adaptive":
        return bt.Pooled(cfg, w, rail._adaptive)
    return Lagged(cfg, w, mode == "separate")


@torch.inference_mode()
def trial(case, mode):
    if sys.platform != "darwin" or case not in CASES:
        raise ValueError("Expected a registered case and Darwin byte units")
    cfg, w, params, data, digest = rail.inputs(case)
    net = network(cfg, w, mode)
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
        rail._path(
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


@torch.inference_mode()
def audit(case, rows):
    cfg, w, params, data, digest = rail.inputs(case)
    oracle = Dory(cfg, {k: z.double() for k, z in w.items()}, recurrent)
    reference = torch.stack([bt.score(oracle, "full", x, params, True) for x in data])
    if not torch.isfinite(reference).all():
        raise ArithmeticError("Nonfinite reference")
    records = {}
    for mode in MODES:
        net = network(cfg, w, mode)
        values = torch.empty((len(data), 4), dtype=torch.float32)
        for i, x in enumerate(data):
            rail._path(net, mode, x, params, values[i], lambda _j: None)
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
            items.append(rail.stats(row))
        error = float((values.double() - reference).abs().max())
        matches = int(((values > 0) == (reference > 0)).sum())
        records[mode] = {
            "rows": items,
            "error": error,
            "matches": matches,
            "accurate": error <= 1e-4 and matches == reference.numel(),
        }
        if mode != "adaptive":
            records[mode].update(rail.compare(records["adaptive"], records[mode]))
    records["separate"]["vsAccumulated"] = rail.compare(
        records["accumulated"], records["separate"]
    )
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
        "separateVsAccumulated": all(
            r["separate"]["vsAccumulated"]["pass"] for r in result.values()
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
