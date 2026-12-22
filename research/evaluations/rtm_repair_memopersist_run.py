"""R7931/32. Strictly restore seven readers and apply them without fitting."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memoparallel_run as r
import rtm_repair_memopersist_data as src
import torch


def restore(weights, width, device):
    budget = r.size(r.layer.Reader(width, "internal"))
    models = {}
    raw = {}
    for path in r.PATHS:
        net = r.select(width, path, budget)
        state = {}
        for key, w in net.state_dict().items():
            k = path + "_" + key.replace(".", "_")
            a = weights[k]
            if (
                k in raw
                or w.shape != a.shape
                or a.dtype != np.float32
                or not np.isfinite(a).all()
            ):
                raise ValueError("Invalid or duplicated weight " + k)
            raw[k] = a
            state[key] = torch.from_numpy(a.copy())
        net.load_state_dict(state, strict=True)
        models[path] = net.eval().requires_grad_(False).to(device)
    raw["params"] = np.array([r.size(v) for v in models.values()])
    np.testing.assert_array_equal(raw["params"], weights["params"])
    if sum(a.size for k, a in raw.items() if k != "params") != raw["params"].sum():
        raise ValueError("Unexpected reader parameters")
    return models, raw


@torch.no_grad()
def capture(tail, tok, d, weights, device):
    np.testing.assert_array_equal(d["profiles"], r.src.TRUST)
    lines = r.tokenize(tok, d["testText"].ravel())
    general = r.tokenize(tok, d["general"])
    if (len(lines), len(general)) != (1024, 120):
        raise ValueError("Unexpected panel")
    models, raw = restore(weights, tail.width, device)
    base, err = r.collect(tail, device, general)
    print("restored", len(models), "frozen readers", flush=True)
    return r.evaluate_panel(
        tail, tok, d, device, lines, general, base, err, models, raw
    )


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7931 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7930])
    prior = root / r.src.file(7919 + j, name).name
    weights = src.io.load(prior, src.PINS[7919 + j])
    info = json.loads(prior.read_text())
    net, tok, rev, mapped = r.checkpoint.reader(name, path, out)
    ids, prefix = r.checkpoint.alternatives(tok)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != info["revision"]
        or ids != info["ids"]
        or info["name"] != name
    ):
        raise ValueError("Unexpected model")
    net.to(device)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(r.Tail(net, ids), tok, d, weights, device)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7930, 7919 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "readers": (*r.PATHS, "disabled"),
            "layout": "Held-out R7930 tools evaluated with restored R7919/20 weights, no training. Same layout as original except training curves and durations omitted.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
