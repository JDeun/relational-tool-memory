"""R9387. Replay training pairs only through the frozen Qwen layer."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaymixfit_data as m
from rtm_repair_memodayfocusgpu_measure import exclusive


def replay(block, raw, gemma):
    import torch
    from rtm_repair_memodayconfidencepair_layer import mix

    source = torch.as_tensor(raw["x"], device="cuda")
    combined = np.empty((2, 9, *source.shape[1:]), np.float32)
    err = np.empty(9)
    for j in range(9):
        p = torch.full((256,), j / 8, dtype=torch.float32, device="cuda")
        h, d, check = mix(block, source.reshape(2, 256, -1), p, gemma)
        err[j] = (h - check).abs().max().item()
        for i, state in enumerate((h, d)):
            combined[i, j] = state.view_as(source[0]).cpu().numpy()
    return {"combined": combined, "error": err}


def main(path, dest, gemma=False, training=True):
    import torch
    import transformers

    n = (9387 if training else 9390) + int(gemma)
    out = dest / m.file(n, m.NAMES[n - 9386]).name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Single CUDA device and full FP32 required")
    if gemma:
        net, tok = m.pair.transfer.gem._load(path)
        revision = m.pair.transfer.gem.REVISION
    else:
        import qwen35_checkpoint as q

        net, tok = q.load_checkpoint(path)
        revision = q.REVISION
    block = net.model.language_model.layers[16].cuda().eval()
    if not training:
        net.cuda().eval()
    versions = [p._version for p in net.parameters()]
    if any(p.dtype != torch.float32 for p in net.parameters()):
        raise ValueError("Non-FP32 parameters")
    exclusive()
    with torch.inference_mode():
        if training:
            raw = replay(
                block, m.pair.transfer.fresh.training("g" if gemma else "q"), gemma
            )
            sources = [9310 if gemma else 9268]
        else:
            from rtm_repair_memodayconfidencepair_qwen import capture

            raw = capture(net, tok, m.read(9386), gemma)
            sources = [9386]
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
            "layout": "Layer 17 mixed factors and mixed products under nine first-side probabilities. Covariance and endpoint replay diagnostics.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
