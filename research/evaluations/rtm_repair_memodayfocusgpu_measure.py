"""R9298. Synchronized FP32 GPU reader timing, allocator peaks and NVML intervals."""

import copy
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfocuscost_measure as base
import rtm_repair_memodayfocuslayout_measure as layout
from rtm_prefix_locks import PINS

focus = base.focus
REG = "3dd3d75a003a92034063c16c585d39aaec31c74c"
NAMES = ("measure", "score", "verify")
ARMS = layout.ARMS


def file(n, label):
    if n not in range(9298, 9301) or label != NAMES[n - 9298]:
        raise ValueError("Invalid GPU reader stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfocusgpu-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9298]), PINS[n])


def exclusive():
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    if set(pids.split()) - {str(os.getpid())}:
        raise RuntimeError("GPU is shared, defer measurement")


def meter(run, raw):
    from rtm_repair_memodayjoule_meter import Counter
    from torch import cuda

    rng = np.random.default_rng(929802)
    raw.update(
        peak=np.empty((24, 9), np.int64),
        baseline=np.empty((24, 9), np.int64),
        energyOrder=np.stack([rng.permutation(9) for _ in range(4)]),
        counter=np.empty((4, 9, 2), np.int64),
        energyWall=np.empty((4, 9), np.int64),
    )
    exclusive()
    for _ in range(3):
        for arm in range(9):
            run(arm, 0)
    for j, row in enumerate(raw["order"]):
        for arm in row.tolist():
            cuda.synchronize()
            cuda.reset_peak_memory_stats()
            raw["baseline"][j, arm] = cuda.memory_allocated()
            t, c = perf_counter_ns(), process_time_ns()
            scores, pred = run(arm, 0)
            cuda.synchronize()
            raw["cpu"][j, arm] = process_time_ns() - c
            raw["wall"][j, arm] = perf_counter_ns() - t
            raw["peak"][j, arm] = cuda.max_memory_allocated()
            raw["scores"][j, arm] = scores.cpu().numpy()
            raw["pred"][j, arm] = pred.cpu().numpy()
            del scores, pred
    exclusive()
    for phase in (1, 2):
        for arm in range(9):
            scores, pred = run(arm, phase)
            raw["scores"][23 + phase, arm] = scores.cpu().numpy()
            raw["pred"][23 + phase, arm] = pred.cpu().numpy()
    states, shapes = zip(*(run(i, 0, True) for i in (0, 7, 8)), strict=True)
    raw["states"] = np.stack(states)
    raw["layout"] = np.asarray(shapes, np.int64)
    with Counter() as nvml:
        for j, row in enumerate(raw["energyOrder"]):
            exclusive()
            for arm in row.tolist():
                cuda.synchronize()
                raw["counter"][j, arm, 0] = nvml.read()
                t = perf_counter_ns()
                for _ in range(1024):
                    run(arm, 0)
                cuda.synchronize()
                raw["energyWall"][j, arm] = perf_counter_ns() - t
                raw["counter"][j, arm, 1] = nvml.read()
            print("Completed energy block", j + 1, flush=True)
    exclusive()
    return raw


def capture(path, out, run_meter):
    import qwen35_checkpoint as q
    import torch

    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Expected one GPU and FP32 matmul")
    model, _ = q.load_checkpoint(path)
    block = copy.deepcopy(model.model.language_model.layers[16])
    with torch.no_grad():
        raw = base.measure(block, 929801, 9, run_meter)
    for source, after in zip(
        model.model.language_model.layers[16].parameters(),
        block.parameters(),
        strict=True,
    ):
        if not torch.equal(source, after.cpu()):
            raise ValueError("Block weights changed")
    return {
        "revision": q.REVISION,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "precision": torch.get_float32_matmul_precision(),
        "threads": 4,
    }, raw


def main(path, dest):
    out = dest / file(9298, "measure").name
    metadata, raw = capture(path, out, meter)
    io.save(
        out,
        {
            "run": 9298,
            "registration": REG,
            "sources": [PINS[n] for n in (9267, 9269, 9270)],
            **metadata,
            "seeds": [929801, 929802],
            "arms": ARMS,
            "layout": "GPU-resident FP32 readers. Synchronized wall and CPU ns, base and peak allocated bytes. NVML cumulative mJ before and after 1024 batches per path, four blocks. Separate CPU packing and head preparation. Competition checks before and after timing blocks.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
