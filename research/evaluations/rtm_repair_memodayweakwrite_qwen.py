"""R9562. Intervene on the weak-evidence component at the same frozen Qwen FFN."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywriter_data as w
from rtm_prefix_locks import PINS

REG = "34ff28583b2e47dc4c711eac8d791f98303105ea"
NAMES = ("qwen", "gemma", "policy", "score", "verify")
ARMS = (
    "writer",
    "noU",
    "noV",
    "invertU",
    "learnX",
    "xNoU",
    "learnZ",
    "zNoU",
    "reverse",
    "old",
)


def file(n, label):
    if n not in range(9562, 9567) or label != NAMES[n - 9562]:
        raise ValueError("Unexpected weak write stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayweakwrite-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9562]), PINS[n])


def modify(params, mode):
    a, b, v, u = params
    if mode == 1:
        return a, b, v, 0 * u
    if mode == 2:
        return a, b, 0 * v, u
    if mode == 3:
        # (V+U) − (1−|s|)U is V+|s|U.
        return a, b, v + u, -u
    if mode != 0:
        raise ValueError("Unknown intervention")
    return params


def replay(block, gemma, x, z, head, weights):
    import torch
    from rtm_repair_memodaywriter_core import read as route

    levels = torch.arange(-4.0, 5.0, device=x.device).reshape(9, 1, 1, 1) / 4
    scores, states = [], []
    for branch, mode in (
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (3, 0),
        (3, 1),
        (4, 0),
        (4, 1),
    ):
        params = modify(weights[{0: 0, 3: 1, 4: 2}[branch]], mode)
        pred, _, moved = route(block, gemma, branch, x, z, levels, head, params)
        scores.append(pred)
        if branch == 0 and mode:
            states.append(moved)
    return torch.stack(scores), torch.stack(states)


def capture(net, gemma):
    import torch
    from rtm_repair_memodaymixfit_fit import heads
    from rtm_repair_memodaywriter_core import coefficients

    i = int(gemma)
    t = w.read(9553 + i)
    raw = w.read(9555 + i)
    params = [[torch.from_numpy(t[k][j]).cuda() for k in "ABVU"] for j in range(3)]
    head = coefficients(heads(pair.read(9486), i), "cuda")
    x, z = [torch.from_numpy(raw[k]).reshape(2, 16, 16, -1).cuda() for k in ("x", "z")]
    scores, moved = replay(
        net.model.language_model.layers[16], gemma, x, z, head, params
    )
    return {
        "scores": scores.cpu().numpy(),
        "moved": moved.reshape(3, 9, 64, 4, -1).cpu().numpy(),
    }


def main(path, dest, gemma=False):
    import rtm_repair_memodayfocusgem_train as gem
    import torch
    import transformers
    from rtm_repair_memodayfocusgpu_measure import exclusive

    n = 9562 + int(gemma)
    out = dest / file(n, NAMES[n - 9562]).name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Single CUDA device and full FP32 required")
    if gemma:
        net, _ = gem._load(path)
        revision = gem.REVISION
    else:
        import qwen35_checkpoint as q

        net, _ = q.load_checkpoint(path)
        revision = q.REVISION
    net.cuda().eval().requires_grad_(False)
    versions = [p._version for p in net.parameters()]
    if any(p.dtype != torch.float32 for p in net.parameters()):
        raise ValueError("Non-FP32 parameters")
    exclusive()
    with torch.inference_mode():
        raw = capture(net, gemma)
    sources = (9486, 9553 + int(gemma), 9555 + int(gemma))
    layout = "Forward-only component ablations. Eight score surfaces from frozen answer states. Mean z at nine ticks for noU, noV and inverted-U, without query history."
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
            "layout": layout,
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
