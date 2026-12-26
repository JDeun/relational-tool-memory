"""GANTLINE. Match the adaptive solver, varying causal convolution storage only.

The two projected-lag paths differ by whether SiLU stores into the newly
created accumulator. Neither the input state nor the model weights are edited.
"""

import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import rtm_repair_memodaydory_batten as bt
import rtm_repair_memodaydory_foremast as fm
import rtm_repair_memodaydory_taffrail as rail
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory, recurrent

CASES = ("1492101", "1492102")
MODES = ("adaptive", "separate", "inplace")
WARM = rail.WARM
STEPS = rail.STEPS
STAGES = rail.STAGES


def order():
    for case in CASES:
        for offset in range(len(MODES)):
            for mode in MODES[offset:] + MODES[:offset]:
                yield case, offset + 1, mode


class Inplace(fm.Lagged):
    def _channels(self, x, path, sizes):
        kernel = self.w[path + "conv1d.weight"][:, 0]
        return tuple(
            F.silu(
                fm.accumulate(self.linear(path + tag + "_proj", x), taps), inplace=True
            )
            for tag, taps in zip("vkq", kernel.split(sizes), strict=True)
        )


def network(cfg, w, mode):
    if mode not in MODES:
        raise ValueError("Unknown convolution path")
    if mode == "inplace":
        return Inplace(cfg, w, True)
    return fm.network(cfg, w, mode)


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


def compare(left, right):
    # TAFFRAIL already enforces accuracy for both arms, three matched
    # repetitions and strict improvements in ms, peak and extra.
    result = rail.compare(left, right)
    for delta, a, b in zip(result["delta"], left["rows"], right["rows"], strict=True):
        for key in ("p95Ms", "medianMs", "usPerRead"):
            delta[key] = b[key] - a[key]
    improved = sum(d["p95Ms"] < 0 for d in result["delta"])
    result["wins"]["p95Ms"] = improved
    result["pass"] = result["pass"] and improved == 3
    return result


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
            "p95": [r["p95Ms"] for r in items],
            "error": error,
            "matches": matches,
            "accurate": error <= 1e-4 and matches == reference.numel(),
        }
        if mode != "adaptive":
            records[mode].update(compare(records["adaptive"], records[mode]))
    records["inplace"]["vsSeparate"] = compare(records["separate"], records["inplace"])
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
        "inplaceVsSeparate": all(
            r["inplace"]["vsSeparate"]["pass"] for r in result.values()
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
