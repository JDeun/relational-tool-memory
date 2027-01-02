"""R6673/74. Full crossed backbone reads, including separate pre-option passes."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_span_capture as span
import torch
from rtm_prefix_locks import PINS

REG = "eaa7e3a5365126ebf02e7c2dc3a0f31b7210161c"
MODELS = {"qwen": 6673, "gemma": 6674}
cap = span.cap
io = span.io


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-crossbody-{label}.json"


def run(name, model, root, out):
    start = perf_counter()
    torch.set_num_threads(4)
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = path(root, 6672, "data")
    z = io.load(data, PINS[6672])
    if json.loads(data.read_text())["registration"] != REG:
        raise ValueError("Changed registration")
    prev = span.path(root, n - 53, name)
    if io.sha(prev) != PINS[n - 53]:
        raise ValueError("Wrong checkpoint record")
    known = json.loads(prev.read_text())
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != known["revision"]
    ):
        raise ValueError("Unexpected model")
    versions = [p._version for p in net.parameters()]
    prompts = np.concatenate([z["full"].ravel(), z["defer"].ravel()])
    if len(set(prompts)) != 3600 or z["prefix"].shape != (1752,):
        raise ValueError("Unexpected displays")
    meta, rows = cap.capture(net, tok, name, prompts)
    print("full", perf_counter() - start, flush=True)
    if meta["question"] != known["question"]:
        raise ValueError("Changed answer vocabulary")
    probe = z["ask"].ravel()
    _, u = cap.capture(net, tok, name, probe)
    rows["askLogits"] = u["logits"].reshape(*z["ask"].shape, 2)
    lengths = np.array(
        [
            len(tok(str(t), return_tensors="pt").input_ids[0])
            for t in np.r_[prompts, probe]
        ]
    )
    rows["tokens"] = lengths
    func = span.gemma_spans if name == "gemma" else span.qwen_spans
    x = func(net, tok, name, z["prefix"])
    rows["lengths"] = x["lengths"]
    rows["middle_mean"] = x["middle_mean"]
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Frozen model changed")
    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "revision": rev,
            "mapped": mapped,
            "name": name,
            "sources": [PINS[6672], PINS[n - 53]],
            "seconds": perf_counter() - start,
            **meta,
            "layout": "Full paired displays for crossed tickets and general controls then 96 fresh defer prompts. Standalone instruction-only order/history scores with positions swapped. Prefix spans recomputed in separate passes before choices.",
        },
        rows,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
