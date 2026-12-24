"""R9553. Train three matched writers against frozen Qwen features."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaywriter_data as m
from rtm_repair_memodayfocusgpu_measure import exclusive


def main(path, dest, gemma=False, training=True):
    import rtm_repair_memodayfocusgem_train as gem
    import torch
    import transformers

    n = (9553 if training else 9555) + int(gemma)
    out = dest / m.file(n, m.NAMES[n - 9550]).name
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
    if training:
        from rtm_repair_memodaywriter_fit import train

        raw = train(net, gemma)
        sources = (9267, 9484 + int(gemma), 9486)
        layout = "Learned A,B,V,U and losses (total, MSE, penalty before multiplier) for internal, direct x and direct z writers. Gradient norm before clipping. Wall ns, process ns, extra peak bytes, allocation base per fit. R9267 train only."
    else:
        from rtm_repair_memodaywriter_layer import capture

        with torch.inference_mode():
            raw = capture(net, tok, gemma)
        sources = (9486, 9550, 9552, 9553 + int(gemma))
        layout = "Frozen answer states and actual hook measurements. Predicted scores at nine ticks and independent timing sample for eight paths. No outcomes."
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
