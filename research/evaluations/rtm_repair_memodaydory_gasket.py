"""GASKET. Isolated FP32 delta-rule benchmark and independent FP64 oracle."""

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
from rtm_repair_memodaydory_gasket_ops import solve
from rtm_repair_memodaydory_model import recurrent

MODES = ("baseline", "scaled", "shared", "chunk")
SEED = 1473201
STEPS = 24
SHAPE = (4, 64, 4, 8, 3, 64, 64)


def order():
    for r, methods in enumerate((MODES, MODES[::-1], MODES[2:] + MODES[:2]), 1):
        for name in methods:
            yield r, name


def digest(tensors):
    h = hashlib.sha256()
    for item in tensors:
        h.update(memoryview(item.contiguous().numpy()))
    return h.hexdigest()


def fixture():
    rng = torch.Generator().manual_seed(SEED)
    b, t, h, n, m, d, f = SHAPE

    def draw(*dims):
        return torch.randn(*dims, generator=rng, dtype=torch.float32)

    def uniform(*dims):
        return torch.rand(*dims, generator=rng, dtype=torch.float32)

    panel = [
        (
            draw(b, t, h, d),
            draw(b, t, m, h, d),
            draw(b, t, m, n, f),
            -0.25 * uniform(b, t, n),
            uniform(b, t, m, n),
        )
        for _ in range(4)
    ]
    head = draw(n, f)
    head = head / head.norm()
    if any(bool(((-z[3]).sum(1) > 32).any()) for z in panel):
        raise ValueError("Unexpected fallback")
    return panel, head, digest([head] + [x for z in panel for x in z])


def read(output, head):
    return (output * head).sum((-2, -1))


def peak():
    if sys.platform != "darwin":
        raise ValueError("This timing record requires Darwin byte units")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


@torch.inference_mode()
def trial(mode):
    panel, head, checksum = fixture()
    values = torch.empty(STEPS, *SHAPE[:2], dtype=torch.float32)
    times = []
    before = peak()
    for sample in panel[:2]:
        read(solve(mode, *sample), head)
    start = perf_counter_ns()
    for i in range(STEPS):
        t = perf_counter_ns()
        values[i] = read(solve(mode, *panel[i % len(panel)]), head)
        times.append(perf_counter_ns() - t)
    total = perf_counter_ns() - start
    end = peak()
    if not torch.isfinite(values).all() or not torch.equal(
        values[:4].repeat(STEPS // 4, 1, 1), values
    ):
        raise ArithmeticError("Unstable readout in measured batches")
    # Outside timing, retain a digest of all hidden values for exact audit.
    states = [solve(mode, *sample) for sample in panel]
    if not torch.equal(
        torch.stack([read(state, head) for state in states]), values[:4]
    ):
        raise ArithmeticError("Timed and replayed scores disagree")
    return {
        "mode": mode,
        "input": checksum,
        "startPeak": before,
        "peak": end,
        "totalNs": total,
        "batchNs": times,
        "states": digest(states),
        "scoreDigest": digest(values),
        "scores": values[:4].tolist(),
    }


def measure():
    rows = []
    for repeat, mode in order():
        raw = subprocess.check_output(
            [sys.executable, __file__, "trial", mode], text=True
        )
        rows.append(dict(json.loads(raw), repeat=repeat))
    return {
        "runs": rows,
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "seed": SEED,
        "shape": list(SHAPE),
    }


def stats(row):
    ns = row["batchNs"]
    if (
        len(ns) != STEPS
        or min(ns) <= 0
        or sum(ns) > row["totalNs"]
        or not 0 < row["startPeak"] <= row["peak"]
    ):
        raise ValueError("Invalid elapsed time or peak")
    return {
        "ms": row["totalNs"] / 1e6,
        "medianMs": statistics.median(ns) / 1e6,
        "p95Ms": sorted(ns)[math.ceil(0.95 * STEPS) - 1] / 1e6,
        "usPerRead": row["totalNs"] / (1000 * STEPS * SHAPE[0] * SHAPE[1]),
        "peak": row["peak"],
        "extra": row["peak"] - row["startPeak"],
    }


def compare(rows):
    items = {m: [] for m in MODES}
    for r in rows:
        items[r["mode"]].append(stats(r))
    result = {}
    for m in MODES[1:]:
        pairs = list(zip(items["baseline"], items[m], strict=True))
        wins = {k: sum(b[k] < a[k] for a, b in pairs) for k in ("ms", "peak", "extra")}
        result[m] = {"wins": wins, "strict": all(v == 3 for v in wins.values())}
    return {"rows": items, "comparisons": result}


@torch.inference_mode()
def check(data):
    rows = data["runs"]
    if (
        [(r["repeat"], r["mode"]) for r in rows] != list(order())
        or data["seed"] != SEED
        or data["shape"] != list(SHAPE)
    ):
        raise ValueError("Unmatched schedule")
    panel, head, checksum = fixture()
    reference = torch.stack([recurrent(*(a.double() for a in z)) for z in panel])
    oracle = read(reference, head.double())
    result = compare(rows)
    result["accuracy"] = {}
    for mode in MODES:
        outputs = [solve(mode, *z) for z in panel]
        scores = torch.stack([read(out, head) for out in outputs])
        expected = digest(outputs)
        repeated = digest(scores.repeat(STEPS // 4, 1, 1))
        for row in rows:
            if row["mode"] == mode and (
                row["input"] != checksum
                or row["states"] != expected
                or row["scoreDigest"] != repeated
                or row["scores"] != scores.tolist()
            ):
                raise ValueError("Synthetic replay failed")
        error = (torch.stack(outputs).double() - reference).abs().max().item()
        score_error = (scores.double() - oracle).abs().max().item()
        hits = int(((scores > 0) == (oracle > 0)).sum())
        ok = bool(error <= 1e-4 and score_error <= 1e-4 and hits == oracle.numel())
        result["accuracy"][mode] = {
            "err": error,
            "readError": score_error,
            "matches": hits,
            "total": oracle.numel(),
            "pass": ok,
        }
    for mode, entry in result["comparisons"].items():
        entry["pass"] = bool(
            entry["strict"]
            and result["accuracy"][mode]["pass"]
            and result["accuracy"]["baseline"]["pass"]
        )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sys.argv[1] == "trial":
        report = trial(sys.argv[2])
    elif sys.argv[1] == "measure":
        report = measure()
    elif sys.argv[1] == "check":
        report = check(json.loads(Path(sys.argv[2]).read_text()))
    else:
        raise ValueError("Unknown command")
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
