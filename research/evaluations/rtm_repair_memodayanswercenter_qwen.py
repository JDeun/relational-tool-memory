"""R9477. Native response bias from the earlier training questions only."""

import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS
from rtm_repair_memodayfocusgpu_measure import exclusive

REG = "1812e448caf2b4628ec2c723077aa4b32e3f3fc5"
NAMES = ["qwen", "gemma", "policy", "score", "verify"]


def file(n, label):
    if n not in range(9477, 9482) or label != NAMES[n - 9477]:
        raise ValueError("Unexpected stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayanswercenter-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9477]), PINS[n])


def capture(net, tok, gemma):
    import rtm_repair_memodayfocuspair_data as focus
    import torch
    from rtm_repair_memodaytwinnative_layer import native, setup

    train = {k[6:]: v for k, v in focus.read(9267).items() if k.startswith("train_")}
    block = net.model.language_model.layers[16]
    ids = [tok.encode(word, add_special_tokens=False) for word in (" Yes", " No")]
    if any(len(t) != 1 for t in ids):
        raise ValueError("Expected two single tokens")
    tokens = torch.tensor(ids, device="cuda").flatten()
    logits = []
    timings = []
    lengths = []
    for i in range(16):
        batch, pos = setup(tok, train, i)
        lengths.append([int(pos[1].sum()) + 32, batch.numel()])
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        values = native(net, block, gemma, batch, pos, 2, 4, tokens)
        torch.cuda.synchronize()
        timings.append(
            [perf_counter_ns() - start, torch.cuda.max_memory_allocated() - before]
        )
        logits.append(values.cpu().numpy())
        del values
    return {
        "logits": np.stack(logits),
        "tokens": tokens.cpu().numpy(),
        "nsPeak": np.array(timings),
        "lengths": np.array(lengths),
    }


def main(path, dest, gemma=False):
    import rtm_repair_memodayfocusgem_train as gem
    import torch
    import transformers

    n = 9477 + int(gemma)
    out = dest / file(n, NAMES[n - 9477]).name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Single CUDA device and full FP32 required")
    if gemma:
        net, tok = gem._load(path)
        revision = gem.REVISION
    else:
        import qwen35_checkpoint as q

        net, tok = q.load_checkpoint(path)
        revision = q.REVISION
    net.cuda().eval()
    versions = [p._version for p in net.parameters()]
    if any(p.dtype != torch.float32 for p in net.parameters()):
        raise ValueError("Non-FP32 parameters")
    exclusive()
    with torch.inference_mode():
        raw = capture(net, tok, gemma)
        sources = [9267]
    torch.cuda.synchronize()
    exclusive()
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(a).all() for a in raw.values()
    ):
        raise ValueError("Changed weights or nonfinite capture")
    io.save(
        out,
        {
            "run": n,
            "registration": REG,
            "sources": [PINS[k] for k in sources],
            "training": False,
            "device": torch.cuda.get_device_name(),
            "revision": revision,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "tf32": False,
            "layout": "R9267 training contexts only. Context, side, item, binary token. Wall ns including first forward and extra peak allocated bytes.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
