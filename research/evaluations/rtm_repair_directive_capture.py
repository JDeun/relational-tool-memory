"""R6495/96. Read both display orders with the new directive questions."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_scope_capture as cap
import torch
from rtm_prefix_locks import PINS

REG = "ef0d46d27b0e9e2dcc01626ac8fcd1022485afe5"
MODELS = {"qwen": 6495, "gemma": 6496}
io = cap.io


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-directive-{label}.json"


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(path(root, 6494, "data"), PINS[6494])
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Unfrozen model")
    prompts = np.concatenate([a[k].ravel() for k in ("check", "ticket", "ordinary")])
    if len(prompts) != 816 or len(set(prompts)) != 816:
        raise ValueError("Repeated prompt")
    meta, v = cap.capture(net, tok, name, prompts)
    v["length"] = np.array([len(tok(str(q)).input_ids) for q in prompts])
    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "sources": [PINS[6494]],
            "revision": rev,
            "name": name,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "288 requested and 288 avoided response prompts, 192 held full prompts and 48 general rows. Two orders per question.",
        },
        v,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
