"""R9099. Use the real block with frozen f and a doubled sign coefficient."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodaystrengthen_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodaygradwrite_run import evaluate
from rtm_repair_memodaytenantflip_layer import Memory


def capture(net, tok, obs, ep):
    head = layer.Reader({k: obs[k] for k in ("mean", "scale", "coef")}, "cpu")
    mem = Memory(obs)
    step = torch.zeros((2, 2, 1025), dtype=torch.float64)
    step[:, 0, :-1] = torch.from_numpy(obs["slopes"][:, :, 0])
    step[:, 0, -1] = torch.from_numpy(obs["bias"][:, 0]) / 10
    direction = []
    for right in ep["right"]:
        mem.update(torch.from_numpy(ep["left"]), torch.from_numpy(right))
        direction.append(mem.relation.clone().numpy())
    return evaluate(net, tok, obs, head, mem, step) | {
        "direction": np.stack(direction),
        "step": step.numpy(),
    }


def main(path, root, dest):
    out = Path(dest) / data.file(9099, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs, ep = [
        data.io.load(Path(root) / data.file(n, k).name, data.PINS[n])
        for n, k in ((9097, "data"), (9098, "extra"))
    ]
    torch.set_num_threads(4)
    start = perf_counter()
    net, tok = q.load_checkpoint(Path(path))
    versions = [p._version for p in net.parameters()]
    raw = capture(net, tok, obs, ep)
    if versions != [p._version for p in net.parameters()] or any(
        not np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Parameters changed or invalid measurement")
    data.io.save(
        out,
        {
            "run": 9099,
            "registration": data.REG,
            "sources": [data.PINS[n] for n in (9097, 9098)],
            "name": "qwen",
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "device": "cpu",
            "layout": "Real responses with s f - b and 2 s f - b. Timing in seconds for shared prefix, initial and amplified block. Sign - then +. No training or new learned coefficients.",
        },
        raw,
    )


if __name__ == "__main__":
    name, path, root, dest = sys.argv[1:]
    if name != "qwen":
        raise ValueError("Expected Qwen")
    main(path, root, dest)
