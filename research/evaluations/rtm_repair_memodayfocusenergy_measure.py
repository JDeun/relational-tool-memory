"""R9301. Extend gross energy intervals for the two very short direct readers."""

import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfocusgpu_measure as gpu
from rtm_prefix_locks import PINS

focus = gpu.focus
REG = "0b213e981479081c33bd3f3ded97774f0da996f8"
NAMES = ("measure", "score", "verify")
PATHS = (2, 4, 3, 7, 8)


def file(n, label):
    if n not in range(9301, 9304) or label != NAMES[n - 9301]:
        raise ValueError("Invalid long interval stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfocusenergy-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9301]), PINS[n])


def meter(run, _scratch):
    from rtm_repair_memodayjoule_meter import Counter
    from torch import cuda

    rng = np.random.default_rng(930101)
    raw = {
        "order": np.stack([rng.permutation(5) for _ in range(4)]),
        "repeats": np.array([65536, 65536, 4096, 4096, 4096]),
        "wall": np.empty((4, 5), np.int64),
        "counter": np.empty((4, 5, 2), np.int64),
        "scores": np.empty((4, 5, 2, 64, 4), np.float32),
        "pred": np.empty((4, 5, 2, 64, 4), bool),
    }
    gpu.exclusive()
    for _ in range(3):
        for arm in range(9):
            run(arm, 0)
    with Counter() as nvml:
        for j, row in enumerate(raw["order"]):
            gpu.exclusive()
            for i in row.tolist():
                arm = PATHS[i]
                cuda.synchronize()
                raw["counter"][j, i, 0] = nvml.read()
                t = perf_counter_ns()
                for _ in range(raw["repeats"][i]):
                    scores, pred = run(arm, 0)
                cuda.synchronize()
                raw["wall"][j, i] = perf_counter_ns() - t
                raw["counter"][j, i, 1] = nvml.read()
                raw["scores"][j, i] = scores.cpu().numpy()
                raw["pred"][j, i] = pred.cpu().numpy()
                gpu.exclusive()
            print("Completed long energy block", j + 1, flush=True)
    return raw


def main(path, dest):
    out = dest / file(9301, "measure").name
    metadata, raw = gpu.capture(path, out, meter)
    io.save(
        out,
        {
            "run": 9301,
            "registration": REG,
            "sources": [PINS[k] for k in (9267, 9269, 9270)],
            **metadata,
            "seed": 930101,
            "arms": [gpu.ARMS[i] for i in PATHS],
            "layout": "Synchronized FP32 intervals in ns, NVML mJ endpoints. 65536 batches of 512 for the first two readers, 4096 otherwise. Last predictions per interval.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
