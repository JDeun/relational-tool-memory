"""R9426. Measure full-state continuous trust updates at three history lengths."""

import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaymixfit_data as panel
import rtm_repair_memodayscalelog_data as history
from rtm_prefix_locks import PINS
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayscalelog_measure import prepare
from rtm_repair_memodayscalelog_store import Store

REG = "212a76e5ef4dcc2fcf9218102a03319cb6518074"
NAMES = ["qwen", "gemma", "score", "verify"]
ARMS = ("inside", "poly", "avgX", "avgZ", "insideOnZ", "off")


def file(n, label):
    if n not in range(9426, 9430) or label != NAMES[n - 9426]:
        raise ValueError("Invalid continuous trust stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypolyhistory-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9426]), PINS[n])


def probability(totals, n):
    full, recent = totals
    return (0.5 + 0.25 * (recent / 10 + (full - recent) / (n - 6))).astype(np.float32)


def stages(reader, arm, inputs, edits):
    import torch

    n = inputs[1].shape[0]
    times = np.empty((9, 3), np.int64)
    probs = np.empty((9, 32), np.float32)
    scores = np.empty((9, 32, 16), np.float32)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    for step in range(9):
        torch.cuda.reset_peak_memory_stats()
        cpu = process_time_ns()
        start = perf_counter_ns()
        if step == 0:
            log = Store(*inputs, True)
            cache = reader.prepare(arm)
        else:
            log.update(*edits[step - 1])
        p = probability(log.totals(), n)
        state, score = reader.read(arm, cache, torch.as_tensor(p, device="cuda"))
        torch.cuda.synchronize()
        wall = perf_counter_ns() - start
        used = process_time_ns() - cpu
        peak = torch.cuda.max_memory_allocated() - base
        if (
            state.shape != (512, reader.x.shape[-1])
            or not state.is_contiguous()
            or score.shape != (32, 16)
        ):
            raise ValueError("Expected full contiguous 512-row outputs")
        if state.dtype != torch.float32 or score.dtype != torch.float32:
            raise ValueError("Invalid output precision")
        times[step] = (wall, used, peak)
        probs[step] = p
        scores[step] = score.cpu().numpy()
        del state, score
    retained = sum(t.untyped_storage().nbytes() for t in cache)
    return times, probs, scores, (log.storage(), retained)


def diagnostic(reader, block, gemma, x, p):
    """Compare every row against the original two-branch intervention outside timers."""
    import torch
    from rtm_repair_memodayconfidencepair_layer import mix

    paired = torch.as_tensor(x, device="cuda").view(2, 256, -1).repeat(1, 2, 1)
    errors = np.empty((3, 9, 3), np.float64)
    restoration = np.empty((3, 4, 6), np.float64)
    cache = [reader.prepare(arm) for arm in range(6)]
    for i in range(3):
        for j in range(9):
            w = torch.as_tensor(p[i, j], device="cuda")
            expected = mix(block, paired, w.repeat_interleave(16), gemma)[0]
            states = [reader.read(a, cache[a], w)[0] for a in range(6)]
            errors[i, j] = [
                (states[0] - expected).abs().max().item(),
                (states[1] - expected).abs().max().item(),
                (states[0] - states[1]).abs().max().item(),
            ]
            if j == 0:
                initial = [value.clone() for value in states]
            elif not j % 2:
                restoration[i, j // 2 - 1] = [
                    (state - before).abs().max().item()
                    for state, before in zip(states, initial, strict=True)
                ]
    return errors, restoration


def measure(block, gemma):
    import torch
    from rtm_repair_memodaypolyhistory_layer import Reader

    idx = int(gemma)
    raw = panel.read(9390 + idx)
    reader = Reader(
        block, raw, heads(panel.read(9389), idx), panel.read(9386)["index"], gemma
    )
    bank = history.read(9329)
    ready = [prepare(bank, i) for i in range(3)]
    rng = np.random.default_rng(942601)
    order = np.stack([rng.permutation(18) for _ in range(24)])
    ns = np.empty((24, 3, 6, 9, 3), np.int64)
    storage = np.empty((24, 3, 6, 2), np.int64)
    weights = np.empty((3, 9, 32), np.float32)
    scores = np.empty((3, 6, 9, 32, 16), np.float32)
    exclusive()
    for _ in range(3):
        for i, a in np.ndindex(3, 6):
            stages(reader, a, *ready[i])
    for repeat, row in enumerate(order):
        for entry in row:
            i, arm = divmod(int(entry), 6)
            times, p, out, size = stages(reader, arm, *ready[i])
            ns[repeat, i, arm] = times
            storage[repeat, i, arm] = size
            if repeat:
                np.testing.assert_array_equal(out, scores[i, arm])
            else:
                scores[i, arm] = out
            if repeat or entry != row[row // 6 == i][0]:
                np.testing.assert_array_equal(p, weights[i])
            else:
                weights[i] = p
        if (repeat + 1) % 8 == 0:
            print("Completed", repeat + 1, flush=True)
            exclusive()
    errors, restoration = diagnostic(reader, block, gemma, raw["x"], weights)
    torch.cuda.synchronize()
    return {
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

    n = 9426 + int(gemma)
    out = dest / file(n, NAMES[n - 9426]).name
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
            "seed": 942601,
            "revision": revision,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(),
            "arms": ARMS,
            "layout": "Repeat, scale, route, step, wall ns CPU ns and extra peak CUDA bytes above pre-session baseline. Storage in CPU history and CUDA cache bytes. Errors vs original internal mix for fresh and reused, then fresh vs reused. Scores verified invariant across repeats, copied to CPU outside timing.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
