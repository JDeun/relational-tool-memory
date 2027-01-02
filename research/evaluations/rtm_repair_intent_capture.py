"""R6481/82. Read both display orders with the new intent questions."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_scope_capture as cap
import torch
from rtm_prefix_locks import PINS

REG = "89dcd79eb30c4bb3dee96f6cb950e93234a36733"
MODELS = {"qwen": 6481, "gemma": 6482}
io = cap.io


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-intent-{label}.json"


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(path(root, 6480, "data"), PINS[6480])
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Unfrozen model")
    prompts = np.concatenate([a[k].ravel() for k in ("train_text", "text")])
    if len(prompts) != 384 or len(set(prompts)) != 384:
        raise ValueError("Repeated prompt")
    meta, v = cap.capture(net, tok, name, prompts)
    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "sources": [PINS[6480]],
            "revision": rev,
            "name": name,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "192 shuffled training rows and 192 held rows. Each question has two contiguous display orders.",
        },
        v,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
