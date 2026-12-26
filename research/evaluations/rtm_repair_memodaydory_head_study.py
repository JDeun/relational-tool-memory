"""Collect synthetic CPU data or verify a separately sealed capture."""

import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_head_bench as bench
import rtm_repair_memodaydory_head_toy as toy
import torch
from rtm_repair_memodaydory_head_count import costs

REG = "8deb1725e98204989e2f6bf3992f3f39dd69e742"
GRID = (len(bench.LENGTHS), bench.REPS, len(bench.OPS))
EPS = {"torch.float32": 2e-5, "torch.float64": 1e-12}
REF = {"grouped": "parallel", "last": "parallel", "tap": "unfold"}


def expected():
    return {
        "registration": REG,
        "host": [sys.platform, platform.machine()],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "threads": 1,
        "steps": bench.STEPS,
        "warmups": 1,
        "ops": list(bench.OPS),
        "seedBase": bench.BASE,
        "toySeeds": list(toy.SEEDS),
        "schedule": [list(x) for x in bench.schedule()],
        "rssBytes": ["start", "priorPeak", "peak"],
        "readers": [c.__name__ for c in toy.READERS],
        "arms": list(toy.ARMS),
        "layout": toy.KIND,
        "tolerances": EPS,
    }


def collect(folder):
    folder.mkdir()
    ns = np.zeros((*GRID, bench.STEPS), np.int64)
    rss = np.zeros((*GRID, 3), np.int64)
    output = np.zeros((*GRID, 32), np.uint8)
    for t, rep, j in bench.schedule():
        op = bench.OPS[j]
        result = subprocess.run(
            [sys.executable, bench.__file__, str(t), op],
            check=True,
            capture_output=True,
            text=True,
        )
        row = json.loads(result.stdout)
        if (row["t"], row["op"], row["threads"], row["torch"]) != (
            t,
            op,
            1,
            torch.__version__,
        ):
            raise ValueError("unexpected worker")
        idx = (bench.LENGTHS.index(t), rep, j)
        ns[idx] = row["ns"]
        rss[idx] = row["rss"]
        output[idx] = np.frombuffer(bytes.fromhex(row["output"]), dtype=np.uint8)
        print(t, rep, op, "collected", flush=True)
    io.save(
        folder / "head.json",
        expected(),
        {"ns": ns, "rss": rss, "output": output, **toy.sweep()},
    )


def compare(ref, new, eps):
    if (
        ref.shape != new.shape
        or ref.dtype != new.dtype
        or not (np.isfinite(ref).all() and np.isfinite(new).all())
    ):
        raise ValueError("Incompatible outputs")
    x = ref.astype(np.float64)
    diff = np.abs(new.astype(np.float64) - x)
    scaled = diff / (1 + np.abs(x))
    return {
        "elements": diff.size,
        "different": int((diff != 0).sum()),
        "violations": int((scaled > eps).sum()),
        "maxAbs": float(diff.max()),
        "maxScaled": float(scaled.max()),
    }


def summarize(ns, rss):
    start, prior, peak = map(int, rss)
    if min(start, prior, min(ns)) <= 0 or peak < max(start, prior):
        raise ValueError("Invalid measurement")
    return {
        "sumNS": int(ns.sum()),
        "medianNS": float(np.median(ns)),
        "p95NS": float(np.percentile(ns, 95)),
        "rss": start,
        "prior": prior,
        "peak": peak,
        "extra": peak - start,
    }


def wins(row, ref):
    return [row[k] < ref[k] for k in ("sumNS", "peak", "extra")]


@torch.inference_mode()
def check_ops(data):
    numeric = {}
    times = {}
    same = {}
    gates = {op: [] for op in REF}
    for size, t in enumerate(bench.LENGTHS):
        values = {}
        for j, op in enumerate(bench.OPS):
            out = bench.operation(op, bench.inputs(t, op))
            h = bench.digest(out)
            key = f"{t}_{op}"
            same[key] = [h == x.tobytes().hex() for x in data["output"][size, :, j]]
            times[key] = [
                summarize(data["ns"][size, r, j], data["rss"][size, r, j])
                for r in range(bench.REPS)
            ]
            values[op] = out.numpy()
        for op, base in REF.items():
            ref = values[base]
            key = f"{t}_{op}"
            numeric[key] = compare(
                ref[:, -1] if op == "last" else ref, values[op], EPS["torch.float32"]
            )
            for row, control in zip(times[key], times[f"{t}_{base}"], strict=True):
                gates[op].append(wins(row, control))
    return {
        "timings": times,
        "matches": same,
        "numeric": numeric,
        "gates": gates,
        "costPass": {k: all(map(all, v)) for k, v in gates.items()},
    }


def check_toy(data):
    actual = toy.sweep()
    if set(actual) | {"ns", "rss", "output"} != set(data):
        raise ValueError("unexpected archive members")
    replay = {}
    comparisons = {}
    counts = {}
    for k, target in actual.items():
        src = data[k]
        if (src.shape, src.dtype) != (target.shape, target.dtype) or src.shape[:3] != (
            len(toy.SEEDS),
            3,
            len(toy.ARMS),
        ):
            raise ValueError(k)
        replay[k] = src.tobytes() == target.tobytes()
        precision, field = k.split("_", 1)
        for i, reader in enumerate(toy.READERS[1:], start=1):
            exact = field in ("bits", "strong", "sent")
            comp = compare(src[:, 0], src[:, i], 0 if exact else EPS[precision])
            if comp["violations"]:
                comp["byArm"] = [
                    compare(src[:, 0, j], src[:, i, j], 0 if exact else EPS[precision])[
                        "violations"
                    ]
                    for j in range(len(toy.ARMS))
                ]
            comparisons[k + "_" + reader.__name__] = comp
    for dt in EPS:

        def field(name, dt=dt):
            return data[f"{dt}_{name}"][:, 2]

        retained = 8 - (field("strong") | field("sent")).sum(-1)
        counts[dt] = {
            "endpointRows": int(retained.sum()),
            "endpointCalls": int((retained > 0).sum()),
            "early": int(field("strong").sum()),
            "sent": int(field("sent").sum()),
            "activeLearnedRows": int(np.any(field("delta")[:, 2] != 0, axis=-1).sum()),
            "activeReverseRows": int(np.any(field("delta")[:, 7] != 0, axis=-1).sum()),
        }
    return {"matches": replay, "numeric": comparisons, "coverage": counts}


def audit(folder, seal):
    path = folder / "head.json"
    data = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **expected(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Changed protocol or versions")
    for k, n, kind in (
        ("ns", bench.STEPS, np.int64),
        ("rss", 3, np.int64),
        ("output", 32, np.uint8),
    ):
        if data[k].shape != (*GRID, n) or data[k].dtype != kind:
            raise ValueError(k)
    ops = check_ops(data)
    routes = check_toy(data)
    replay = all(routes["matches"].values()) and all(map(all, ops["matches"].values()))
    numeric = all(
        v["violations"] == 0 for part in (ops, routes) for v in part["numeric"].values()
    )
    example = costs(b=8, t=64)
    return {
        "seal": seal,
        "registration": REG,
        "outputsReproduced": replay,
        "withinTolerance": numeric,
        "operations": ops,
        "toy": routes,
        "denseGDP": costs(b=2, t=64),
        "denseBatch8T64": {k: example[k] for k in ("convolution", "projections")},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) == 3 and sys.argv[1] == "collect":
        collect(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "audit":
        print(
            json.dumps(
                audit(Path(sys.argv[2]), sys.argv[3]), sort_keys=True, allow_nan=False
            )
        )
    else:
        raise SystemExit("collect DIR | audit DIR JSON_SHA256")
