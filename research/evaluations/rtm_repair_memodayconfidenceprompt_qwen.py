"""R9375. Timed single-query judgments from raw bilingual strings."""

import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayconfidencelog_fit as log
import rtm_repair_memodayconfidencepair_data as pair
from rtm_prefix_locks import PINS
from rtm_repair_memodayfocusgpu_measure import exclusive

REG = "1bcb37476c2850883535a2aafc1b0bd62d5656ff"
NAMES = ["qwen", "gemma", "score", "verify"]
ARMS = ("product", "sparse", "direct", "post", "hz", "softX", "softHz", "pairedX")
IDS = (0, 0, 3, 4, 5, 6, 8, 3)


def file(n, label):
    if n not in range(9375, 9379) or label != NAMES[n - 9375]:
        raise ValueError("Invalid memodayconfidenceprompt stage")
    return (
        io.ROOT
        / f"rtm-autoresearch-{n}-prefix-repair-memodayconfidenceprompt-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9375]), PINS[n])


def selection():
    rng = np.random.default_rng(937501)
    edges = np.concatenate([rng.permutation(4) for _ in range(16)])
    keys = rng.integers([128, 6, 3, 2], size=(64, 4))
    return np.column_stack((edges, keys))


def measure(net, tok, gemma):
    import rtm_repair_memodayconfidenceprompt_layer as layer
    import torch

    if ARMS != layer.ARMS or IDS != layer.IDS:
        raise ValueError("Unexpected arms")
    conf = log.read(9363)
    data = pair.read(9365)
    run = layer.prepare(net, tok, pair.transfer.fresh.old("g" if gemma else "q"), gemma)
    rng = np.random.default_rng(937502)
    sequence = rng.permutation(64)
    order = np.stack([rng.permutation(8) for _ in sequence])
    keys = selection()
    tasks = []
    for i, (edge, h, w, f, t) in enumerate(keys):
        addr = (h, w, f, 16 * t + i // 4)
        side = int(conf["sign"][addr] < 0)
        level = int(conf["level"][addr])
        reports = tuple(str(s) for s in data["reports"][i, data["index"][i, edge]])
        tasks.append((i % 2, str(data["questions"][i]), reports, side, level))
    ns = np.empty((64, 8, 3), np.int64)
    tokens = np.empty_like(ns)
    scores = np.empty((64, 8), np.float32)
    exclusive()
    for i in sequence[:3]:
        for j in range(8):
            run(j, *tasks[i])[0].item()
    torch.cuda.synchronize()
    for k, i in enumerate(sequence):
        args = tasks[i]
        for arm in order[k].tolist():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            c = process_time_ns()
            t = perf_counter_ns()
            out, rows, length, padded = run(arm, *args)
            score = out.item()
            torch.cuda.synchronize()
            wall = perf_counter_ns() - t
            cpu = process_time_ns() - c
            ns[i, arm] = (wall, cpu, torch.cuda.max_memory_allocated() - baseline)
            tokens[i, arm] = (rows, length, padded)
            if out.dtype != torch.float32 or out.ndim != 0:
                raise ValueError("Expected a scalar FP32 score")
            scores[i, arm] = score
            del out
        if (k + 1) % 16 == 0:
            print("Completed queries", k + 1, flush=True)
            exclusive()
    return {
        "ns": ns,
        "tokens": tokens,
        "scores": scores,
        "order": order,
        "sequence": sequence,
        "keys": keys,
    }


def main(path, dest, gemma=False):
    import torch
    import transformers

    n = 9375 + int(gemma)
    out = dest / file(n, NAMES[n - 9375]).name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Single CUDA device and FP32 required")
    if gemma:
        model, tok = pair.transfer.gem._load(path)
        revision = pair.transfer.gem.REVISION
    else:
        import qwen35_checkpoint as q

        model, tok = q.load_checkpoint(path)
        model.cuda()
        revision = q.REVISION
    model.eval()
    versions = [p._version for p in model.parameters()]
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Invalid model precision")
    with torch.inference_mode():
        raw = measure(model, tok, gemma)
    if versions != [p._version for p in model.parameters()] or not all(
        np.isfinite(v).all() for v in raw.values()
    ):
        raise ValueError("Changed weights or nonfinite capture")
    exclusive()
    io.save(
        out,
        {
            "run": n,
            "registration": REG,
            "sources": [PINS[k] for k in (9311 if gemma else 9269, 9363, 9365)],
            "seeds": [937501, 937502],
            "revision": revision,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(),
            "arms": ARMS,
            "layout": "64 questions, eight arms. One decision from prompt construction to scalar retrieval. Synchronized elapsed and CPU nanoseconds, extra CUDA peak bytes, report count and actual and padded input token counts.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
