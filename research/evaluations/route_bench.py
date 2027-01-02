"""Single-process-per-method CPU bench. No old run directories are required."""

import json
import lzma
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as clock

METHODS = ("inside", "two", "mixture", "three", "external", "single", "one", "entropy")
ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-route-494"


def rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
        1 if sys.platform == "darwin" else 1024
    )


def worker(name):
    import numpy as np
    import torch
    from route_graph import table
    from route_lab import Delivery
    from route_memory import Routes
    from route_policy import choose, plan
    from route_trial import CONFIG, apply_answer, infer

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw = json.load(sys.stdin)
    table()
    batches = []
    for tag in "ab":
        env = {k: np.array(v) for k, v in raw[tag]["env"].items()}
        for start in range(0, 512, 64):
            batch = Delivery(**{k: v[start : start + 64] for k, v in env.items()})
            batches.append((tag, batch))
    base = rss()
    weights = {tag: raw[tag]["weights"] for tag in "ab"}
    nets = {
        t: {"inside": Routes.load(weights[t]["inside"]["weights"])}
        if name in CONFIG
        else {}
        for t in "ab"
    }
    ready = rss()

    def serve(tag, env):
        t0 = clock()
        data = env.public()
        t1 = clock()
        p, depth, _, _ = infer(name, data, weights[tag], nets[tag], measure=False)
        t2 = clock()
        a, counts = plan(p, *data[2:], return_counts=True)
        t3 = clock()
        y = env.probe(a)
        t4 = clock()
        updated = apply_answer(name, p, data[3], a, y)
        pair = choose(updated, data[2])
        t5 = clock()
        return {
            "a": a.tolist(),
            "y": y.tolist(),
            "pair": pair.tolist(),
            "depth": depth.tolist(),
            "candidates": counts.tolist(),
            "ns": [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4],
        }

    # First batch warms kernels and allocation pools. Every measurement
    # starts from immutable source records, with no shared prediction cache.
    serve(*batches[0])
    warmed = rss()
    original = [serve(t, e) for t, e in batches]
    peak = rss()
    fixes = []
    for i, (tag, env) in enumerate(batches):
        t0 = clock()
        edited = env.edit([0])
        edit_ns = clock() - t0
        changed = serve(tag, edited)
        t0 = clock()
        undone = edited.edit([0])
        undo_ns = clock() - t0
        restored = serve(tag, undone)
        for key in ("a", "y", "pair", "depth", "candidates"):
            assert restored[key] == original[i][key]
        fixes.append(
            {
                "edit_ns": edit_ns,
                "undo_ns": undo_ns,
                "changed": changed,
                "restore_ns": restored["ns"],
            }
        )
    return {
        "method": name,
        "batches": original,
        "updates": fixes,
        "rss_bytes": {
            "base": base,
            "ready": ready,
            "warmed": warmed,
            "served": peak,
            "final": rss(),
        },
    }


def measure():
    payload = {}
    for tag in "ab":
        raw = json.loads(lzma.decompress((ROOT / f"{tag}.json.xz").read_bytes()))
        tr = raw["training"]
        payload[tag] = {
            "env": raw["env"],
            "weights": {
                "inside": {"weights": tr["inside"]["weights"]},
                "single": tr["single"],
                "mixture": tr["mixture"],
            },
        }
        del raw
    data = json.dumps(payload).encode()
    rounds = []
    for order in (METHODS, METHODS[::-1], METHODS[3:] + METHODS[:3]):
        records = []
        for name in order:
            run = subprocess.run(
                [sys.executable, __file__, name],
                input=data,
                stdout=subprocess.PIPE,
                check=True,
            )
            records.append(json.loads(run.stdout))
        rounds.append(records)
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "rounds": rounds,
    }


if __name__ == "__main__":
    result = worker(sys.argv[1]) if len(sys.argv) > 1 else measure()
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))
