"""Measure temporary memory for the batched writer across its supported grid."""

import argparse
import json
import resource
import subprocess
import sys
from dataclasses import replace
from itertools import cycle, islice
from pathlib import Path
from time import perf_counter_ns

import torch
from safetensors.torch import load_file

from rtm_batched_axis_memory import BatchedWriteAxis, evidence
from rtm_complement_memory import PolarRelation

RUN = 551
SIZES = 16, 64, 128, 256
PAIR_LIMIT = 131_072


def peak_mib():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 ** (2 if sys.platform == "darwin" else 1))


def profile(archive, weights, size, limited):
    artifact = json.loads(archive.read_text())
    support, queries, _, _ = evidence(artifact["rows"][10])
    records = tuple(replace(row, identity=f"replay-{i:04d}")
                    for i, row in enumerate(islice(cycle(support), size)))
    memory = PolarRelation().eval().requires_grad_(False)
    memory.load_state_dict(load_file(weights), strict=True)
    reader = BatchedWriteAxis(memory, pair_limit=PAIR_LIMIT if limited else None)
    with torch.inference_mode():
        reader.restore(records[:16], 0)
        reader.predict(queries)
        baseline = peak_mib()
        start = perf_counter_ns()
        reader.restore(records, 1)
        elapsed = (perf_counter_ns() - start) / 1e6
        predictions = reader.predict(queries)
        peak = peak_mib()
    return {"observationCount": size, "batches": reader.batch_sizes, "writeMs": elapsed,
            "baselineMiB": baseline, "peakMiB": peak, "additionalPeakMiB": peak - baseline,
            "probabilities": predictions}


def compare(archive, weights):
    result = {}
    for size in SIZES:
        entry = {}
        for name in ("full", "limited"):
            command = (sys.executable, __file__, "--archive", str(archive), "--weights", str(weights),
                       "--profile", str(size), name)
            entry[name] = json.loads(subprocess.check_output(command, timeout=90))
        full, limited = (entry[name]["probabilities"] for name in ("full", "limited"))
        assert all((p is None) == (q is None) and (p is None or (p >= .5) == (q >= .5))
                   for p, q in zip(full, limited, strict=True))
        entry["maxProbabilityDelta"] = max((abs(p - q) for p, q in zip(full, limited, strict=True) if p is not None),
                                           default=0.)
        assert entry["maxProbabilityDelta"] <= 2e-5
        result[size] = entry
    assert result[16]["limited"]["batches"] == result[16]["full"]["batches"] == [16]
    large = result[256]
    assert sum(large["limited"]["batches"]) == sum(large["full"]["batches"]) == 16
    reduction = 1 - large["limited"]["additionalPeakMiB"] / large["full"]["additionalPeakMiB"]
    return {"run": RUN, "pairLimit": PAIR_LIMIT, "profiles": result, "peakGrowthReductionAt256": reduction}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--profile", nargs=2, metavar=("COUNT", "MODE"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.profile:
        count, mode = args.profile
        assert int(count) in SIZES and mode in {"full", "limited"}
        report = profile(args.archive, args.weights, int(count), mode == "limited")
    else:
        report = compare(args.archive, args.weights)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
