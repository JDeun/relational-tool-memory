"""R6612/13. Read shuffled instruction variants without either choice."""

import json
import sys
from pathlib import Path
from time import perf_counter

import rtm_repair_scope_capture as cap
import torch
from rtm_prefix_locks import PINS

REG = "bf6f60d8227d79c339cd61864148d5ad09c55372"
MODELS = {"qwen": 6612, "gemma": 6613}
io = cap.io


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-criteria-{label}.json"


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    source = path(root, 6611, "data")
    a = io.load(source, PINS[6611])
    if json.loads(source.read_text())["registration"] != REG:
        raise ValueError("Mismatched registration")
    prev = root / f"rtm-autoresearch-{n - 183}-prefix-repair-priority-{name}.json"
    io.load(prev, PINS[n - 183])
    orig = json.loads(prev.read_text())
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != orig["revision"]
    ):
        raise ValueError("Wrong revision")
    prompts = a["prefix"]
    if len(prompts) != 192 or len(set(prompts)) != 192:
        raise ValueError("Prompt collision")
    meta, v = cap.capture(net, tok, name, prompts)
    if meta["question"] != orig["question"]:
        raise ValueError("Changed vocabulary")
    rows = {"prefix_" + k: v[k] for k in ("middle", "mlpInput")}
    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "sources": [PINS[6611], PINS[n - 183]],
            "revision": rev,
            "name": name,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "Frozen middle and final pre-MLP states in shuffled order. No display or key.",
        },
        rows,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
