"""Public EDDY replay with an independent two-state FP64 calculation."""

import hashlib
import json
import math
import sys
from pathlib import Path

import rtm_repair_memodaydory_eddy_bench as bench
import rtm_repair_memodaydory_eddy_law as law
import torch


def replay(args, seed):
    """Initialize a common state, replay the old and corrected value including additive terms."""
    k, b, dv, keys, gates, decay, q, _ = (x.double() for x in args)
    n, d = k.shape
    f = dv.shape[-1]
    generator = torch.Generator().manual_seed(1000000 + seed)

    def rand(*dims):
        return torch.randn(*dims, generator=generator, dtype=torch.float64)

    state = rand(n, d, f)
    original = rand(n, f)
    tail = rand(len(keys), 3, n, f)

    def step(s, key, gate, value):
        innovation = value - (s * key[:, :, None]).sum(1)
        return s + key[:, :, None] * (gate * innovation)[:, None, :]

    def run(value):
        s = step(state, k, b, value)
        for i in range(len(keys)):
            s = s * decay[i, :, None]
            for j in range(3):
                s = step(s, keys[i, j], gates[i, j], tail[i, j])
        return (q[:, :, None] * s).sum(1) / math.sqrt(d)

    return run(original + dv) - run(original)


def case(record, y, ref, axis):
    t = sorted(record["timingsNs"])
    if len(t) != bench.ROUNDS or min(t) <= 0 or record["threads"] != 1:
        raise ValueError("Invalid timing")
    if record["bits"] != bench.bits(y, axis) or record["outputDigest"] != bench.digest(
        [y]
    ):
        raise ValueError("Changed binary or raw read")
    high = record["peak"]
    if high < record["peakBefore"] or high < record["residentStart"]:
        raise ValueError("Invalid peak counters")
    error = float((y - ref).abs().max())
    reference = bench.bits(ref, axis.double())
    flips = sum(a != b for a, b in zip(record["bits"], reference, strict=True))
    return {
        "totalNs": sum(t),
        "medianNs": t[len(t) // 2],
        "p95Ns": t[math.ceil(0.95 * len(t)) - 1],
        "peak": high,
        "extra": high - record["residentStart"],
        "growth": high - record["peakBefore"],
        "maxError": error,
        "signErrors": flips,
        "passed": flips == 0 and error <= 1e-5,
    }


@torch.inference_mode()
def grade(root, private=None):
    rows = {}
    for seed, method in bench.schedule():
        stem = f"{seed}-{method}"
        raw = json.loads((root / (stem + ".json")).read_text())
        if raw["method"] != method or raw["seed"] != seed:
            raise ValueError("Wrong schedule")
        args = bench.inputs(seed)
        if raw["inputDigest"] != bench.digest(args):
            raise ValueError("Different input")
        if private:
            buf = (private / (stem + ".f32")).read_bytes()
            if hashlib.sha256(buf).hexdigest() != raw["outputDigest"]:
                raise ValueError("Local vector mismatch")
            y = torch.frombuffer(bytearray(buf), dtype=torch.float32).view_as(args[2])
        else:
            y = bench.OPS[method](*args)
        ref = replay(args, seed)
        rows.setdefault(str(seed), {})[method] = case(raw, y, ref, args[-1])

    def wins(method):
        return all(
            group[method]["passed"]
            and all(
                group[method][metric] < group[other][metric]
                for metric in ("totalNs", "peak", "extra")
                for other in bench.METHODS
                if method != other
            )
            for group in rows.values()
        )

    return {
        "exact": law.verify(),
        "runs": rows,
        "strictWinners": [method for method in bench.METHODS if wins(method)],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(
        json.dumps(
            grade(*map(Path, sys.argv[1:])), sort_keys=True, indent=2, allow_nan=False
        )
    )
