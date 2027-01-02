"""R6305/06. Capture held questions, two past pairs per family and controls."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_scope_capture as cap
import torch
from rtm_prefix_locks import PINS

REG = "87f2d2921d287d0a12d467b759f34188792eab6e"
MODELS = {"qwen": 6305, "gemma": 6306}


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-offset-{label}.json"


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = cap.io.load(path(root, 6304, "data"), PINS[6304])
    if a["train"].shape != (96,) or a["current"].shape != (48, 2):
        raise ValueError("Unexpected split")
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Model unfrozen")
    prompts = np.concatenate([a[k].ravel() for k in ("current", "past", "ordinary")])
    meta, v = cap.capture(net, tok, name, prompts)
    cap.io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "source": PINS[6304],
            "revision": rev,
            "mapped": mapped,
            "name": name,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "96 held focus, 48 past and 48 ordinary prompts in both display orders.",
        },
        v,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
