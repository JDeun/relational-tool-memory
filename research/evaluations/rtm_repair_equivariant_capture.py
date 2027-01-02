"""R6514/15. Read priority questions and neutral tickets, retaining unchanged anchors."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_scope_capture as cap
import torch
from rtm_prefix_locks import PINS

REG = "621cea53f517bf4ad29c83a516535cea96623755"
MODELS = {"qwen": 6514, "gemma": 6515}
io = cap.io


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-equivariant-{label}.json"


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(path(root, 6513, "data"), PINS[6513])
    prev = root / f"rtm-autoresearch-{n - 85}-prefix-repair-priority-{name}.json"
    frozen = io.load(prev, PINS[n - 85])
    orig = json.loads(prev.read_text())
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != orig["revision"]
    ):
        raise ValueError("Wrong revision")
    prompts = np.concatenate([a[k].ravel() for k in ("current", "defer")])
    if len(prompts) != 192 or len(set(prompts)) != 192:
        raise ValueError("Prompt collision")
    meta, v = cap.capture(net, tok, name, prompts)
    if meta["question"] != orig["question"]:
        raise ValueError("Changed vocabulary")
    rows = {
        k: np.concatenate([x[:96], frozen[k][96:144], x[96:192], frozen[k][240:]])
        for k, x in v.items()
    }
    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "sources": [PINS[6513], PINS[n - 85]],
            "revision": rev,
            "name": name,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "New priority queries, prior cached anchors, new deferred queries, cached 24 neutral inputs and cached general controls. Same revision.",
        },
        rows,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
