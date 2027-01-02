"""R6588/89. Read priority questions and neutral tickets, retaining unchanged anchors."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_scope_capture as cap
import torch
from rtm_prefix_locks import PINS

REG = "8204b5f49e9f333f72b6ac167f6c51cc9b4ec0a2"
MODELS = {"qwen": 6588, "gemma": 6589}
io = cap.io


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-replica-{label}.json"


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(path(root, 6587, "data"), PINS[6587])
    prev = root / f"rtm-autoresearch-{n - 159}-prefix-repair-priority-{name}.json"
    frozen = io.load(prev, PINS[n - 159])
    orig = json.loads(prev.read_text())
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != orig["revision"]
    ):
        raise ValueError("Wrong revision")
    prompts = np.concatenate(
        [a[k].ravel() for k in ("current", "defer", "ordinary", "literal", "prefix")]
    )
    if len(prompts) != 624 or len(set(prompts)) != 624:
        raise ValueError("Prompt collision")
    meta, v = cap.capture(net, tok, name, prompts)
    if meta["question"] != orig["question"]:
        raise ValueError("Changed vocabulary")
    rows = {
        k: np.concatenate(
            [x[:96], frozen[k][96:144], x[96:192], frozen[k][240:264], x[192:240]]
        )
        for k, x in v.items()
    }
    for k, x in v.items():
        rows["literal_" + k] = x[240:336]
        if k in ("middle", "residual", "mlpInput"):
            rows["prefix_" + k] = x[336:]
    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "sources": [PINS[6587], PINS[n - 159]],
            "revision": rev,
            "name": name,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "New priority queries, prior cached anchors, new deferred queries, cached 24 neutral inputs, fresh general controls and separate literal and pre-choice states. Same revision.",
        },
        rows,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
