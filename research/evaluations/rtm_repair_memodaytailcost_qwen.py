"""R9493. Measure latency and memory through Qwen decisions."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaytailcost_plan as m
from rtm_repair_memodayfocusgpu_measure import exclusive


def main(path, dest, gemma=False):
    import rtm_repair_memodayfocusgem_train as gem
    import torch
    import transformers

    n = 9493 + int(gemma)
    out = dest / m.file(n, m.NAMES[n - 9492]).name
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
        from rtm_repair_memodaymixfit_fit import heads
        from rtm_repair_memodaytailcost_layer import capture

        raw = capture(
            net,
            tok,
            gemma,
            m.pair.read(9482),
            heads(m.pair.read(9486), int(gemma)),
            m.read(9492),
        )
        sources = [9482, 9486, 9492]
        layout = "32 paired sites, five paths. Input tokens on device to 16 binary scores on device, warmed and synchronized. Wall ns, CPU ns, extra allocated bytes and baseline allocated bytes. No SQL or tokenizer."
    torch.cuda.synchronize()
    exclusive()
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(a).all() for a in raw.values()
    ):
        raise ValueError("Changed weights or nonfinite capture")
    m.io.save(
        out,
        {
            "run": n,
            "registration": m.REG,
            "sources": [m.PINS[k] for k in sources],
            "arms": m.ARMS,
            "training": False,
            "device": torch.cuda.get_device_name(),
            "revision": revision,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "tf32": False,
            "layout": layout,
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
