"""R9484. Record Qwen training states for same-head comparisons."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaytailpair_data as m
from rtm_repair_memodayfocusgpu_measure import exclusive


def main(path, dest, gemma=False, training=True):
    import rtm_repair_memodayfocusgem_train as gem
    import torch
    import transformers

    n = (9484 if training else 9487) + int(gemma)
    out = dest / m.file(n, m.NAMES[n - 9482]).name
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
        if training:
            from rtm_repair_memodaytailpair_layer import train

            bank = {
                k[6:]: v
                for k, v in m.focus.read(9267).items()
                if k.startswith("train_")
            }
            raw = train(net, tok, bank, gemma)
            sources = [9267]
            layout = "Unmodified x,z and terminal h on R9267 training only. Full terminal wall/CPU ns and extra peak allocated bytes including first pass. Separate x,z extraction excluded."
        else:
            from rtm_repair_memodaytailpair_layer import capture

            raw = capture(net, tok, m.read(9482), gemma)
            sources = [9482]
            layout = "Unmodified x,z,h and mean terminal pair states before/after FFN translation at nine ticks. Wall/CPU ns and additional peak allocated bytes up to terminal states. No vocabulary projection or ridge costs."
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
            "order_seed": None if training else 948701,
            "training": False,
            "training_panel": training,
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
