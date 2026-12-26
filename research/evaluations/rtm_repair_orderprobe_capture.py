"""R6656/57. Classify the two orders using the frozen backbone alone."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_scope_capture as cap
import torch
from rtm_prefix_locks import PINS

REG = "d9015efa70aef7ea6cb18436b130374d4038ec5f"
MODELS = {"qwen": 6656, "gemma": 6657}
io = cap.io


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-orderprobe-{label}.json"


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    source = path(root, 6655, "data")
    a = io.load(source, PINS[6655])
    if json.loads(source.read_text())["registration"] != REG:
        raise ValueError("Mismatched registration")
    prev = root / f"rtm-autoresearch-{n - 13}-prefix-repair-guard-{name}.json"
    io.load(prev, PINS[n - 13])
    orig = json.loads(prev.read_text())
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != orig["revision"]
    ):
        raise ValueError("Wrong revision")
    prompts = a["prompt"].ravel()
    if len(set(prompts)) != 136:
        raise ValueError("Prompt collision")
    meta, v = cap.capture(net, tok, name, prompts)
    if meta["question"] != orig["question"]:
        raise ValueError("Token vocabulary")
    length = np.array(
        [len(tok(str(s), return_tensors="pt").input_ids[0]) for s in prompts]
    )
    rows = {"logits": v["logits"].reshape(68, 2, 2), "length": length.reshape(68, 2)}
    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "sources": [PINS[6655], PINS[n - 13]],
            "revision": rev,
            "name": name,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "Shuffled instruction, display, answer token. Token counts include both counterbalanced options.",
        },
        rows,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
