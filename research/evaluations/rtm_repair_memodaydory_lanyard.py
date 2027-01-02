"""LANYARD. Two pooled rows vs a full synthetic CPU output projection.

No model files or device data. Use measure first and verify the sealed
record separately. Only the two final vector summaries are consumed.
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

import numpy as np

LENGTHS = (8, 64)
MODES = ("full", "fold")
STEPS = 40
BATCH = 4
TOL = 1e-4


def fixture(t):
    if t not in LENGTHS:
        raise ValueError("Invalid length")
    rng = np.random.default_rng(998301 + t)

    def normal(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    w = normal(1024, 3072)
    w /= 32
    head = normal(6144)
    samples = []
    for _ in range(4):
        y = normal(BATCH, t, 1024)
        skip = normal(BATCH, t, 3072)
        logits = normal(BATCH, t)
        x = np.exp(logits - logits.max(-1, keepdims=True))
        p = x / x.sum(-1, keepdims=True)
        a = np.stack((p, np.full_like(p, 1 / t)), axis=1)
        samples.append((y, skip, a))
    return w, head, samples


def digest(w, head, samples):
    h = hashlib.sha256()
    for x in [w, head, *(x for batch in samples for x in batch)]:
        h.update(memoryview(x))
    return h.hexdigest()


def read(mode, proj, head, sample):
    y, residual, weight = sample
    if mode == "full":
        tmp = y.reshape(-1, y.shape[-1]) @ proj
        tmp = tmp.reshape(residual.shape)
        tmp += residual
        pooled = weight @ tmp
    elif mode == "fold":
        middle = weight @ y
        tmp = middle.reshape(-1, y.shape[-1]) @ proj
        pooled = tmp.reshape(len(y), 2, -1)
        pooled += weight @ residual
    else:
        raise ValueError("Unknown projection mode")
    x = pooled.reshape(len(y), -1)
    return (x @ head) / np.sqrt((x * x).sum(-1))


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def timed(mode, t):
    if sys.platform != "darwin":
        raise ValueError("Darwin peak byte units expected")
    w, h, samples = fixture(t)
    tag = digest(w, h, samples)
    ns = []
    values = np.empty((STEPS, BATCH), dtype=np.float32)
    start_peak = peak()
    for k in range(2):
        read(mode, w, h, samples[k])
    begin = perf_counter_ns()
    for i in range(STEPS):
        then = perf_counter_ns()
        values[i] = read(mode, w, h, samples[i % 4])
        ns.append(perf_counter_ns() - then)
    elapsed = perf_counter_ns() - begin
    final = peak()
    if not np.isfinite(values).all() or min(ns) <= 0 or sum(ns) > elapsed:
        raise ArithmeticError("Invalid sample")
    return {
        "mode": mode,
        "tokens": t,
        "digest": tag,
        "batchNs": ns,
        "totalNs": elapsed,
        "startPeak": start_peak,
        "peak": final,
        "scores": values.tolist(),
    }


def order():
    for i in range(3):
        step = -1 if i == 1 else 1
        for t in LENGTHS[::step]:
            for mode in MODES[::step]:
                yield i + 1, t, mode


def measure():
    runs = []
    for repeat, t, mode in order():
        data = subprocess.check_output(
            [sys.executable, __file__, "trial", mode, str(t)], text=True
        )
        runs.append(dict(json.loads(data), repeat=repeat))
    return {"runs": runs, "numpy": np.__version__, "platform": platform.machine()}


def reference(t):
    w, head, batches = fixture(t)
    tag = digest(w, head, batches)
    ref = []
    proj = w.astype(np.float64)
    for y, res, a in batches:
        # Full projection in FP64, then pool and normalize each row explicitly.
        h = y.astype(np.float64) @ proj + res
        for values, weights in zip(h, a, strict=True):
            x = (weights.astype(np.float64) @ values).flatten()
            ref.append(np.dot(x / np.linalg.norm(x), head))
    return tag, np.array(ref).reshape(4, BATCH)


def check(data):
    rows = data["runs"]
    if [(r["repeat"], r["tokens"], r["mode"]) for r in rows] != list(order()):
        raise ValueError("Invalid order")
    result = {}
    for t in LENGTHS:
        tag, oracle = reference(t)
        report = {k: [] for k in MODES}
        for r in rows:
            if r["tokens"] != t:
                continue
            z = np.asarray(r["scores"])
            ns = r["batchNs"]
            if (
                r["digest"] != tag
                or z.shape != (STEPS, BATCH)
                or not np.array_equal(z, np.tile(z[:4], (STEPS // 4, 1)))
                or len(ns) != STEPS
                or min(ns) <= 0
                or sum(ns) > r["totalNs"]
                or not 0 < r["startPeak"] <= r["peak"]
            ):
                raise ValueError("Wrong record")
            err = float(np.max(np.abs(z[:4] - oracle)))
            exact = int(((z[:4] > 0) == (oracle > 0)).sum())
            if not err <= TOL or exact != oracle.size:
                raise ArithmeticError("Wrong decision or excessive error")
            report[r["mode"]].append(
                {
                    "ms": r["totalNs"] / 1e6,
                    "medianMs": statistics.median(ns) / 1e6,
                    "p95Ms": sorted(ns)[math.ceil(0.95 * len(ns)) - 1] / 1e6,
                    "usPerMatch": r["totalNs"] / (STEPS * BATCH * 1000),
                    "peak": r["peak"],
                    "extra": r["peak"] - r["startPeak"],
                    "error": err,
                    "matches": exact,
                }
            )
        wins = {
            k: sum(
                b[k] < a[k] for a, b in zip(report["full"], report["fold"], strict=True)
            )
            for k in ("ms", "peak", "extra")
        }
        result[str(t)] = {
            "rows": report,
            "wins": wins,
            "strict": all(v == 3 for v in wins.values()),
        }
    return result


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "trial":
        out = timed(sys.argv[2], int(sys.argv[3]))
    elif stage == "measure":
        out = measure()
    elif stage == "check":
        out = check(json.loads(Path(sys.argv[2]).read_text()))
    else:
        raise ValueError("Unknown stage")
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
