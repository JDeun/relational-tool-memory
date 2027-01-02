"""SCULL. Public CPU microbenchmark on fresh, deterministic synthetic signals.

Generate and time in one process per arm and repetition. Use a second step
to compare to the independent FP64 state reference after sealing raw results.
No checkpoint, vendor history, or device measurement is used here.
"""

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_oar as oar

LENGTHS = (8, 64)
MODES = ("full-total", "oar-total", "full-effect", "oar-effect")
SEEDS = range(993801, 993929)
ROTATIONS = ((0, 1, 2, 3), (3, 2, 1, 0), (1, 2, 3, 0))
FLAGS = ("-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror")


def record(sample, t):
    u, keys, values, q, w = sample
    if t not in LENGTHS or keys.shape != (64, 3, 64) or values.shape != (64, 3, 32):
        raise ValueError("Unexpected sequence")
    flat = np.concatenate(
        (u, q[t - 1], w[t - 1], np.concatenate((keys, values), axis=-1).ravel())
    )
    if len(flat) != 64 + 64 + 32 + 192 * 96 or not np.isfinite(flat).all():
        raise ValueError("Invalid input")
    return flat.astype("<f8").tobytes()


def validate(row, mode, t):
    if row["mode"] != mode or row["tokens"] != t:
        raise ValueError("Wrong arm")
    if (
        any(len(row[k]) != 128 for k in ("signs", "fallback"))
        or len(row["batchNs"]) != 80
    ):
        raise ValueError("Wrong sample size")
    if any(type(x) != int or abs(x) > 1 for x in row["signs"]) or any(
        type(x) != int or x not in (0, 1) for x in row["fallback"]
    ):
        raise ValueError("Invalid decision")
    if mode.startswith("full") and any(row["fallback"]):
        raise ValueError("Unexpected second pass")
    if min(row["batchNs"]) <= 0 or sum(row["batchNs"]) > row["totalNs"]:
        raise ValueError("Invalid time")
    if (
        row["startPeakBytes"] <= 0
        or row["addedPeakBytes"] < 0
        or row["peakBytes"] - row["startPeakBytes"] != row["addedPeakBytes"]
    ):
        raise ValueError("Invalid resident bytes")
    if row["stateBytes"] != 64 * 32 * 8 or row["sketchBytes"] != (
        131 * 8 if mode.startswith("oar") else 0
    ):
        raise ValueError("Wrong workspace")
    return row


def run():
    if sys.platform != "darwin" or sys.byteorder != "little":
        raise RuntimeError("Only Darwin ru_maxrss measured in this trial")
    cc = "clang++"
    code = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory(prefix="rtm-scull-") as work:
        binary = Path(work) / "runner"
        subprocess.run([cc, *FLAGS, str(code), "-o", str(binary)], check=True)
        paths = {t: Path(work) / f"in{t}" for t in LENGTHS}
        for t, file in paths.items():
            with file.open("xb") as out:
                for seed in SEEDS:
                    out.write(record(oar.fixture(seed, tokens=64), t))
        runs = []
        for i, order in enumerate(ROTATIONS):
            for t in LENGTHS if i != 1 else LENGTHS[::-1]:
                for j in order:
                    tag = MODES[j]
                    row = json.loads(
                        subprocess.check_output(
                            [str(binary), str(paths[t]), tag, str(t)]
                        )
                    )
                    runs.append(dict(validate(row, tag, t), repeat=i + 1))
        return {
            "runs": runs,
            "flags": FLAGS,
            "machine": platform.machine(),
            "compiler": subprocess.check_output(
                [cc, "--version"], text=True
            ).splitlines()[0],
            "inputDigests": {
                str(t): hashlib.sha256(f.read_bytes()).hexdigest()
                for t, f in paths.items()
            },
        }


def oracle(sample, t):
    u, keys, values, qs, ws = sample
    q, w = qs[t - 1], ws[t - 1]

    def read(written):
        state = np.zeros((64, 32))
        if written:
            state[:, 0] = u
        for ks, vs in zip(keys[:t], values[:t], strict=True):
            state *= oar.DECAY
            for k, v in zip(ks, vs, strict=True):
                r = v - state.T @ k
                state += oar.BETA * np.outer(k, oar.response(r, "soft"))
        return q @ state @ w

    b, a = read(False), read(True)
    _, _, _, audit = oar.single(sample, t)
    scores = {"total": a, "effect": a - b}
    return {
        k: (int(np.sign(v)), 1 - audit[k]["forward"][0], float(abs(v)))
        for k, v in scores.items()
    }


def metrics(row):
    ordered = sorted(row["batchNs"])
    return {
        "totalMs": row["totalNs"] / 1e6,
        "batchMedianMs": statistics.median(ordered) / 1e6,
        "batchP95Ms": ordered[math.ceil(0.95 * len(ordered)) - 1] / 1e6,
        "usPerCorrect": row["totalNs"] / 640e3,
        "startPeakBytes": row["startPeakBytes"],
        "peakBytes": row["peakBytes"],
        "addedPeakBytes": row["addedPeakBytes"],
        "pageBytes": row["pageBytes"],
    }


def summarize(data):
    rows = data["runs"]
    expected = [
        (i + 1, t, MODES[j])
        for i, order in enumerate(ROTATIONS)
        for t in (LENGTHS if i != 1 else LENGTHS[::-1])
        for j in order
    ]
    if [(r["repeat"], r["tokens"], r["mode"]) for r in rows] != expected:
        raise ValueError("Invalid schedule")
    for row in rows:
        validate(row, row["mode"], row["tokens"])
    result = {}
    for t in LENGTHS:
        h = hashlib.sha256()
        ref = []
        for seed in SEEDS:
            x = oar.fixture(seed, tokens=64)
            h.update(record(x, t))
            ref.append(oracle(x, t))
        if h.hexdigest() != data["inputDigests"][str(t)]:
            raise ValueError("Input changed")
        result[t] = {}
        for task in ("total", "effect"):
            signs, fallbacks, margins = zip(*(r[task] for r in ref), strict=True)
            entry = {
                "n": len(ref),
                "minAbsReference": min(margins),
                "fallbacks": sum(fallbacks),
            }
            for path in ("full", "oar"):
                measures = []
                for row in rows:
                    if row["tokens"] != t or row["mode"] != path + "-" + task:
                        continue
                    if tuple(row["signs"]) != signs or (
                        path == "oar" and tuple(row["fallback"]) != fallbacks
                    ):
                        raise ArithmeticError(
                            "Disagreement with exact signs or registered fallback"
                        )
                    measures.append(metrics(row))
                entry[path] = measures
            entry["strictAllThree"] = {
                metric: all(
                    a[metric] < b[metric]
                    for a, b in zip(entry["oar"], entry["full"], strict=True)
                )
                for metric in ("totalMs", "peakBytes", "addedPeakBytes")
            }
            result[t][task] = entry
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--score", type=Path)
    args = p.parse_args()
    out = summarize(json.loads(args.score.read_text())) if args.score else run()
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
