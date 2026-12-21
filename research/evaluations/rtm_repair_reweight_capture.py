"""R6414/15. Capture held questions, two past pairs per family and controls."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_scope_capture as cap
import torch
from rtm_prefix_locks import PINS

REG = "c54c4d727e799970760ef954b65b8bd3433d6fa2"
MODELS = {"qwen": 6414, "gemma": 6415}


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-reweight-{label}.json"


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = cap.io.load(path(root, 6413, "data"), PINS[6413])
    if a["past"].shape != (6, 2, 2, 2) or a["current"].shape != (48, 2):
        raise ValueError("Unexpected split")
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Model unfrozen")
    prompts = np.concatenate(
        [a[k].ravel() for k in ("current", "past", "defer", "ordinary")]
    )
    meta, v = cap.capture(net, tok, name, prompts)
    cap.io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "source": PINS[6413],
            "revision": rev,
            "mapped": mapped,
            "name": name,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "96 held focus, 48 past, 96 deferred and 48 ordinary prompts in both display orders.",
        },
        v,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
