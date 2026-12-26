"""R6736/37. Cross new instruction pairs while retaining independent gate activations."""

import json
import sys
from pathlib import Path
from time import perf_counter

import rtm_repair_span_capture as span
import torch
from rtm_prefix_locks import PINS

cap = span.cap
io = cap.io
REG = "a8121180886e4d1eff854a41a5b25113e1340eb3"
MODELS = {"qwen": 6736, "gemma": 6737}


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-gatehold-{label}.json"


def run(name, model, root, out):
    return collect(name, model, root, out, 6735, "gatehold", REG, 104)


def collect(name, model, root, out, source, tag, reg, count):
    def datafile(folder, k, label):
        return folder / f"rtm-autoresearch-{k}-prefix-repair-{tag}-{label}.json"

    start = perf_counter()
    torch.set_num_threads(4)
    n = source + 1 + (MODELS[name] - 6736)
    dest = datafile(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = datafile(root, source, "data")
    a = io.load(data, PINS[source])
    ref = MODELS[name] - 63
    original = root / f"rtm-autoresearch-{ref}-prefix-repair-crossbody-{name}.json"
    if (
        io.sha(original) != PINS[ref]
        or json.loads(data.read_text())["registration"] != reg
    ):
        raise ValueError("Changed recording source")
    known = json.loads(original.read_text())
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != known["revision"]
    ):
        raise ValueError("Unexpected checkpoint")
    versions = [p._version for p in net.parameters()]
    probe = a["ask"].ravel()
    full = a["full"].ravel()
    if (
        len(set(full)) != 1536
        or len(set(probe)) != 2 * count
        or len(set(a["prefix"])) != 768
    ):
        raise ValueError("Display overlap")
    meta, u = cap.capture(net, tok, name, probe)
    print("probe", perf_counter() - start, flush=True)
    again, v = cap.capture(net, tok, name, full)
    if meta["question"] != known["question"] or meta != again:
        raise ValueError("Unstable question positions")
    for key in ("middle", "residual", "mlpInput", "logits"):
        v["ask_" + key] = u[key].reshape(count, 2, -1)
    print("full", perf_counter() - start, flush=True)
    take = span.gemma_spans if name == "gemma" else span.qwen_spans
    x = take(net, tok, name, a["prefix"])
    v["lengths"] = x["lengths"]
    v["middle_mean"] = x["middle_mean"]
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Model parameter update")
    io.save(
        dest,
        {
            "run": n,
            "registration": reg,
            "sources": [PINS[ref], PINS[source]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "Two orders for each instruction and each held display. Three frozen last-token features for the instruction only and separate forward passes over body and question before seeing the options.",
        },
        v,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
