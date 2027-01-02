"""R9371. Cost of scoring from common layer-17 inputs with frozen trust."""

import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayconfidencelog_fit as log
import rtm_repair_memodayconfidencepair_data as pair
from rtm_prefix_locks import PINS
from rtm_repair_memodayfocusgpu_measure import exclusive

REG = "126cf5340a019155cde7b2ac531b21bb670bdbfc"
NAMES = ["qwen", "gemma", "score", "verify"]
ARMS = (
    "product",
    "direct",
    "post",
    "hz",
    "softX",
    "softZ",
    "softHz",
    "meanProduct",
    "concat",
    "postConcat",
    "sparse",
)
IDS = (0, 3, 4, 5, 6, 7, 8, 9, 12, 13, 0)


def file(n, label):
    if n not in range(9371, 9375) or label != NAMES[n - 9371]:
        raise ValueError("Invalid memodayconfidencecost stage")
    return (
        io.ROOT
        / f"rtm-autoresearch-{n}-prefix-repair-memodayconfidencecost-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9371]), PINS[n])


def measure(block, gemma):
    import rtm_repair_memodayconfidencecost_layer as layer
    import torch

    if layer.ARMS != ARMS or layer.IDS != IDS:
        raise ValueError("Unexpected GPU arms")
    conf = log.read(9363)
    sign, level = [conf[k][:24, :, :3].copy() for k in ("sign", "level")]
    if not np.isin(sign, (-1, 1)).all() or not np.isin(level, range(4, 9)).all():
        raise ValueError("Invalid routing values")
    sign, level = (torch.as_tensor(a, device="cuda") for a in (sign, level))
    run = layer.prepare(
        block,
        pair.read(9366 + int(gemma))["x"],
        pair.transfer.fresh.old("g" if gemma else "q"),
        pair.read(9365)["index"],
        gemma,
    )
    grid = (24, 6, 3, 11)
    rng = np.random.default_rng(937101)
    order = (
        np.stack([rng.permutation(11) for _ in range(432)])
        .astype(np.int8)
        .reshape(grid)
    )
    ns = np.empty((*grid, 3), np.int64)
    scores = np.empty((*grid, 2, 16, 16), np.float32)
    exclusive()
    for _ in range(3):
        for arm in range(11):
            run(arm, sign[0, 0, 0], level[0, 0, 0])
    torch.cuda.synchronize()
    for index in np.ndindex(*grid[:-1]):
        s, c = sign[index], level[index]
        for arm in order[index].tolist():
            key = (*index, arm)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start_cpu = process_time_ns()
            start = perf_counter_ns()
            out = run(arm, s, c)
            torch.cuda.synchronize()
            elapsed = perf_counter_ns() - start
            cpu = process_time_ns() - start_cpu
            ns[key] = (elapsed, cpu, torch.cuda.max_memory_allocated() - base)
            if out.shape != (2, 16, 16) or out.dtype != torch.float32:
                raise ValueError("Unexpected FP32 outputs")
            scores[key] = out.cpu().numpy()
            del out
        if index[0] % 8 == 7 and index[1:] == (5, 2):
            print("Completed histories", index[0] + 1, flush=True)
            exclusive()
    return {"ns": ns, "scores": scores, "order": order}


def main(path, dest, gemma=False):
    import torch
    import transformers

    n = 9371 + int(gemma)
    out = dest / file(n, NAMES[n - 9371]).name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Single CUDA device and FP32 required")
    if gemma:
        model, _ = pair.transfer.gem._load(path)
        revision = pair.transfer.gem.REVISION
    else:
        import qwen35_checkpoint as q

        model, _ = q.load_checkpoint(path)
        revision = q.REVISION
    block = model.model.language_model.layers[16].cuda().eval()
    versions = [p._version for p in block.parameters()]
    if any(p.dtype != torch.float32 for p in block.parameters()):
        raise ValueError("Invalid model precision")
    with torch.inference_mode():
        raw = measure(block, gemma)
    if versions != [p._version for p in block.parameters()] or not all(
        np.isfinite(v).all() for v in raw.values()
    ):
        raise ValueError("Changed weights or nonfinite capture")
    exclusive()
    io.save(
        out,
        {
            "run": n,
            "registration": REG,
            "sources": [
                PINS[k]
                for k in (9311 if gemma else 9269, 9363, 9365, 9367 if gemma else 9366)
            ],
            "seed": 937101,
            "revision": revision,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(),
            "arms": ARMS,
            "layout": "24 histories x 6 worlds x 3 phases x 11 score-only routes. Synchronized elapsed and process CPU nanoseconds, incremental CUDA peak bytes. Input packing and historical routing are outside the timing window.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
