"""R9449. Fuse report products when building complete trust caches."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaymixfit_data as panel
import rtm_repair_memodayscalelog_data as history
from rtm_prefix_locks import PINS
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaypolyhistory_qwen import stages
from rtm_repair_memodayscalelog_measure import prepare

REG = "a42e67360b77207c9a6afb388270c581e0bd733c"
NAMES = ["qwen", "gemma", "score", "verify"]
ARMS = ("base", "poly256", "inplace", "separate", "avgX", "avgZ", "avgZ256", "avgZ128")


def file(n, label):
    if n not in range(9449, 9453) or label != NAMES[n - 9449]:
        raise ValueError("Invalid continuous trust stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfusedtrust-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9449]), PINS[n])


def diagnostic(reader, p):
    import torch

    references = (0, 0, 0, 0, 4, 5, 5, 5)
    errors = np.empty((3, 9, 8))
    restoration = np.empty((3, 4, 8))
    cache = [reader.prepare(a) for a in range(8)]
    for i in range(3):
        for j in range(9):
            w = torch.as_tensor(p[i, j], device="cuda")
            states = [reader.read(a, cache[a], w)[0] for a in range(8)]
            errors[i, j] = [
                (state - states[ref]).abs().max().item()
                for state, ref in zip(states, references, strict=True)
            ]
            if j == 0:
                initial = [v.clone() for v in states]
            elif j % 2 == 0:
                restoration[i, j // 2 - 1] = [
                    (v - x).abs().max().item()
                    for v, x in zip(states, initial, strict=True)
                ]
    return errors, restoration


def measure(block, gemma):
    import torch
    from rtm_repair_memodayfusedtrust_layer import Reader

    idx = int(gemma)
    raw = panel.read(9390 + idx)
    reader = Reader(
        block, raw, heads(panel.read(9389), idx), panel.read(9386)["index"], gemma
    )
    product_error, first_call = reader.validate_products()
    bank = history.read(9329)
    ready = [prepare(bank, i) for i in range(3)]
    rng = np.random.default_rng(944901)
    order = np.stack([rng.permutation(24) for _ in range(24)])
    ns = np.empty((24, 3, 8, 9, 3), np.int64)
    storage = np.empty((24, 3, 8, 2), np.int64)
    weights = np.empty((3, 9, 32), np.float32)
    scores = np.empty((3, 8, 9, 32, 16), np.float32)
    exclusive()
    for _ in range(3):
        for i, a in np.ndindex(3, 8):
            stages(reader, a, *ready[i])
    for repeat, row in enumerate(order):
        for entry in row:
            i, arm = divmod(int(entry), 8)
            times, p, out, size = stages(reader, arm, *ready[i])
            ns[repeat, i, arm] = times
            storage[repeat, i, arm] = size
            if repeat:
                np.testing.assert_array_equal(out, scores[i, arm])
            else:
                scores[i, arm] = out
            if repeat or entry != row[row // 8 == i][0]:
                np.testing.assert_array_equal(p, weights[i])
            else:
                weights[i] = p
        if (repeat + 1) % 8 == 0:
            print("Completed", repeat + 1, flush=True)
            exclusive()
    errors, restoration = diagnostic(reader, weights)
    torch.cuda.synchronize()
    return {
        "productError": product_error,
        "firstCallNs": first_call,
        "order": order,
        "ns": ns,
        "storage": storage,
        "scores": scores,
        "p": weights,
        "errors": errors,
        "restoration": restoration,
    }


def main(path, dest, gemma=False):
    import torch
    import transformers
    import triton

    n = 9449 + int(gemma)
    out = dest / file(n, NAMES[n - 9449]).name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Single GPU FP32 required")
    if gemma:
        model, _ = panel.pair.transfer.gem._load(path)
        revision = panel.pair.transfer.gem.REVISION
    else:
        import qwen35_checkpoint as q

        model, _ = q.load_checkpoint(path)
        revision = q.REVISION
    block = model.model.language_model.layers[16].cuda().eval()
    versions = [p._version for p in block.parameters()]
    if any(p.dtype != torch.float32 for p in block.parameters()):
        raise ValueError("Non-FP32 parameters")
    with torch.inference_mode():
        raw = measure(block, gemma)
    exclusive()
    if versions != [p._version for p in block.parameters()] or not all(
        np.isfinite(v).all() for v in raw.values()
    ):
        raise ValueError("Changed layer or nonfinite measurements")
    io.save(
        out,
        {
            "run": n,
            "registration": REG,
            "sources": [PINS[k] for k in (9329, 9386, 9389, 9390 + int(gemma))],
            "seed": 944901,
            "revision": revision,
            "triton": triton.__version__,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(),
            "arms": ARMS,
            "layout": "Repeat, scale, route, step, wall ns CPU ns and extra peak CUDA bytes above pre-session baseline. Storage in CPU history and CUDA cache bytes. Full-state errors relative to the corresponding baseline poly, direct X or direct Z. Product errors and first calls for in-place then separate output. First kernel call may include compilation. Scores verified invariant across repeats, copied to CPU outside timing.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
