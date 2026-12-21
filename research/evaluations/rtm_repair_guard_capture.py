"""R6643/44. Capture both development roles, using only R6563 bodies."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_scope_capture as cap
import torch
from rtm_prefix_locks import PINS

REG = "8caea849d9f521bd52ba78a205277ae25113380d"
MODELS = {"qwen": 6643, "gemma": 6644}
io = cap.io


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-guard-{label}.json"


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    source = path(root, 6642, "data")
    a = io.load(source, PINS[6642])
    if json.loads(source.read_text())["registration"] != REG:
        raise ValueError("Mismatched registration")
    prev = root / f"rtm-autoresearch-{n - 79}-prefix-repair-tied-{name}.json"
    frozen = io.load(prev, PINS[n - 79])
    orig = json.loads(prev.read_text())
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != orig["revision"]
    ):
        raise ValueError("Wrong revision")
    prompts = np.concatenate([a["current"].ravel(), a["literal"].ravel()])
    if len(set(prompts)) != 192 or len(set(a["prefix"])) != 120:
        raise ValueError("Prompt collision")

    meta, v = cap.capture(net, tok, name, prompts)
    if meta["question"] != orig["question"]:
        raise ValueError("Changed vocabulary")
    rows = {k: np.concatenate([x[:96], frozen[k][96:]]) for k, x in v.items()}
    rows.update({"literal_" + k: x[96:] for k, x in v.items()})

    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "sources": [PINS[6642], PINS[n - 79]],
            "revision": rev,
            "name": name,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "First 96 rows for development action requests, retained late anchors and ordinary rows. Literal fields provide the other 96 development displays.",
        },
        rows,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
