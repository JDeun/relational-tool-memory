"""R9318. Frozen Gemma and Qwen heads precede this new question capture."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodayfreshpair_data as m
from rtm_repair_memodayfocusgpu_measure import exclusive


def capture_panel(path, dest, gemma, module, n, bank, sources):
    import torch
    import transformers

    out = dest / module.file(n, "gemma" if gemma else "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("One CUDA device and FP32 matmul required")
    if gemma:
        net, tok = m.gem._load(path)
        capture = m.gem.capture
        revision = m.gem.REVISION
    else:
        import qwen35_checkpoint as q
        from rtm_repair_memodayfocuspair_train import capture

        net, tok = q.load_checkpoint(path)
        net.cuda()
        revision = q.REVISION
    versions = [p._version for p in net.parameters()]
    exclusive()
    with torch.inference_mode():
        raw = capture(net, tok, bank, False)
    torch.cuda.synchronize()
    exclusive()
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(v).all() for v in raw.values()
    ):
        raise ValueError("Model mutation or nonfinite states")
    m.io.save(
        out,
        {
            "run": n,
            "registration": module.REG,
            "sources": [m.PINS[k] for k in sources],
            "revision": revision,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(),
            "precision": torch.get_float32_matmul_precision(),
            "tf32": False,
            "layout": "New two-question panel after freezing all readouts. Actual sign-conditioned intervention on both routes in the first context. Unbound probes outside the question panel.",
        },
        raw,
    )


def main(path, dest, gemma=False):
    m.read(9317)
    capture_panel(
        path, dest, gemma, m, 9319 if gemma else 9318, m.read(9316), (9316, 9317)
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
