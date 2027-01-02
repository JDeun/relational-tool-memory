"""R9348. Matched FP32 reader timing with primary records and discovered groups."""

import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaycompete_data as compete
import rtm_repair_memodaytransferpair_data as transfer
from rtm_prefix_locks import PINS
from rtm_repair_memodaycompete_policy import phases
from rtm_repair_memodayfocusgpu_measure import exclusive

REG = "9047496e1440e8d79167f37e70ddb07c8fa4b6d2"
NAMES = ["qwen", "gemma", "score", "verify"]


def file(n, label):
    if n not in range(9348, 9352) or label != NAMES[n - 9348]:
        raise ValueError("Invalid memodaygroupcost stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaygroupcost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9348]), PINS[n])


ARMS = ("shared", "off", "direct", "post", "hz")


def measure(block, gemma):
    import torch
    from rtm_repair_memodaygroupcost_layer import RoutedReader
    from rtm_repair_memodaygroupcost_memory import RelationHistory

    bank = compete.read(9343)
    probe = phases(compete.read(9344))[:24]
    panel = transfer.read(9324 + int(gemma))
    index = transfer.read(9323)["index"]
    heads = transfer.fresh.old("g" if gemma else "q")

    def cuda(a):
        return torch.as_tensor(a, device="cuda")

    reader = RoutedReader(block, cuda(panel["x"]), heads, gemma, cuda(index)).eval()
    states = [cuda(panel[k]) for k in ("h", "off", "x", "z", "z")]
    rng = np.random.default_rng(934801)
    shape = (24, 6, 5, 3)
    raw = {k: np.empty(shape, np.int64) for k in ("wall", "cpu", "peak")}
    raw.update(
        order=np.stack([rng.permutation(5) for _ in range(144)]).reshape(24, 6, 5),
        group=np.empty((24, 32), bool),
        sign=np.empty((*shape, 32), np.int8),
        prefer=np.empty(shape, bool),
        storage=np.empty(24, np.int64),
        scores=np.empty((*shape, 2, 64, 4), np.float32),
        pred=np.empty((*shape, 2, 64, 4), bool),
        error=np.empty(shape, np.float64),
    )

    def memory(i):
        return RelationHistory(
            bank["episodes"][i],
            bank["packed"][i],
            torch.from_numpy(bank["totals"][i]),
            "cuda",
        )

    def invoke(history, reply, arm):
        sign, prefer = history(reply)
        h, y, pred = reader(arm, sign)
        return h, y, pred, sign, prefer

    def record(pos, result):
        h, y, pred, sign, prefer = result
        arm = pos[2]
        both = states[arm]
        if arm == 1:
            target = both[None].expand_as(h)
        else:
            pick = sign.view(2, 16).repeat_interleave(4, dim=1)
            target = torch.where(pick[..., None, None] > 0, both[0], both[1])
        raw["error"][pos] = (target - h).abs().max().item()
        for key, arr in (
            ("sign", sign),
            ("prefer", prefer),
            ("scores", y),
            ("pred", pred),
        ):
            raw[key][pos] = arr.cpu().numpy()

    exclusive()
    warm = memory(0)
    first = cuda(probe[0, 0, 0])
    for _ in range(3):
        for a in range(5):
            invoke(warm, first, a)
    del warm, first
    torch.cuda.synchronize()
    for i, row in enumerate(raw["order"]):
        mem = memory(i)
        raw["storage"][i] = mem.storage()
        raw["group"][i] = mem.masks[1].cpu().numpy()
        replies = cuda(probe[i])
        for world, order in enumerate(row):
            for arm in order.tolist():
                for phase in range(3):
                    pos = i, world, arm, phase
                    reply = replies[phase, world]
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    baseline = torch.cuda.memory_allocated()
                    c = process_time_ns()
                    t = perf_counter_ns()
                    result = invoke(mem, reply, arm)
                    torch.cuda.synchronize()
                    raw["wall"][pos] = perf_counter_ns() - t
                    raw["cpu"][pos] = process_time_ns() - c
                    raw["peak"][pos] = torch.cuda.max_memory_allocated() - baseline
                    record(pos, result)
                    del result, reply
        del mem, replies
        if (i + 1) % 8 == 0:
            print("Completed histories", i + 1, flush=True)
            exclusive()
    return raw


def main(path, dest, gemma=False):
    import torch
    import transformers

    n = 9348 + int(gemma)
    out = dest / file(n, NAMES[n - 9348]).name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Single CUDA device and FP32 required")
    if gemma:
        model, _ = transfer.gem._load(path)
        revision = transfer.gem.REVISION
    else:
        import qwen35_checkpoint as q

        model, _ = q.load_checkpoint(path)
        revision = q.REVISION
    block = model.model.language_model.layers[16].cuda().eval()
    versions = [p._version for p in block.parameters()]
    if any(p.dtype != torch.float32 for p in block.parameters()):
        raise ValueError("Invalid model precision")
    with torch.no_grad():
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
                for k in (
                    9311 if gemma else 9269,
                    9323,
                    9325 if gemma else 9324,
                    9343,
                    9344,
                )
            ],
            "seed": 934801,
            "revision": revision,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(),
            "arms": ARMS,
            "layout": "24 histories x six worlds x five readers x three phases. Synchronized ns incl. hypothesis selection, final layer-17 states and binary decisions. Bytes of persistent history buffers and incremental peak.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
