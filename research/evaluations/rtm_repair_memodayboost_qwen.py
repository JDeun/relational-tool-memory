"""R9572. Physical validation and timing of the amplified Qwen writer."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodayboost_data as m
from rtm_repair_memodayfocusgpu_measure import exclusive


def main(path, dest, gemma=False):
    import rtm_repair_memodayfocusgem_train as gem
    import torch
    import transformers

    n = 9572 + int(gemma)
    out = dest / m.file(n, m.NAMES[n - 9570]).name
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
    from rtm_repair_memodayboost_layer import capture

    with torch.inference_mode():
        raw = capture(net, tok, gemma)
    sources = (9486, 9553 + int(gemma), 9570, 9571)
    layout = "R9555 full measurements for the new panel plus mean states, shift, error and scores at double amplitude. Timing is for double amplitude only. R9571 is used only through the pinned sample of signed endpoint choices."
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
