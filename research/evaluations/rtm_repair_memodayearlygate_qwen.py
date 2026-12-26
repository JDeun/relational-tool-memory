"""R9521. Measure latency and memory through Qwen decisions."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodayearlygate_data as m
from rtm_repair_memodayfocusgpu_measure import exclusive


def main(path, dest, gemma=False):
    import rtm_repair_memodayfocusgem_train as gem
    import torch
    import transformers

    n = 9521 + int(gemma)
    out = dest / m.file(n, m.NAMES[n - 9518]).name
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
        import rtm_repair_memodaytailgate_fit as gate
        import rtm_repair_memodaytailpair_data as previous
        from rtm_repair_memodayearlygate_layer import benchmark, capture
        from rtm_repair_memodaymixfit_fit import heads

        head = heads(previous.read(9486), int(gemma)) | heads(
            gate.read(9497), int(gemma)
        )
        bank = m.read(9518)
        raw = capture(net, tok, bank, gemma)
        raw.update(benchmark(net, tok, gemma, bank, head, m.read(9520)))
        sources = [9486, 9497, 9518, 9520]
        layout = "Untranslated x,z,h pairs and translated means in z,h by tick. Full-block and compact diagnostics. Timed routes 0-6 FP32 scores, elapsed/CPU ns and added peak bytes, allocation before call. Timing plan only, no history or labels."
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
            "arms": m.ARMS[:7],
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
