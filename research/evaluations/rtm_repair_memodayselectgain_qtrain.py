"""R9588. Frozen Qwen control-question endpoints on training text only."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodayselectgain_data as m
from rtm_repair_memodayfocusgpu_measure import exclusive


def main(path, dest, gemma=False, training=True):
    import rtm_repair_memodayfocusgem_train as gem
    import torch
    import transformers

    n = (9588 if training else 9591) + int(gemma)
    out = dest / m.file(n, m.NAMES[n - 9586]).name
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
    net.cuda().eval().requires_grad_(False)
    versions = [p._version for p in net.parameters()]
    if any(p.dtype != torch.float32 for p in net.parameters()):
        raise ValueError("Non-FP32 parameters")
    exclusive()
    with torch.inference_mode():
        if training:
            from rtm_repair_memodayselectgain_null import train

            raw = train(net, tok, gemma)
            sources = tuple(start for _, start, _ in m.TRAIN)
            layout = "FFN input with the two fixed control questions on five historical panels only. Synchronized elapsed and CPU ns, extra peak bytes and token counts."
        else:
            from rtm_repair_memodayselectgain_layer import capture

            raw = capture(net, tok, gemma)
            sources = (9486, 9553 + int(gemma), 9586, 9587, 9590)
            layout = "Ordinary and doubled endpoint responses, neutral controls and selective timing. R9587 only supplies the locked timing sample. No test outcomes."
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
            "training": training,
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
