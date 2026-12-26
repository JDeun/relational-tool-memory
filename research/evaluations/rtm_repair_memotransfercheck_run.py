"""R7967/68. Apply all seven R7946/47 readers to unseen tools, without fitting."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memoseparate_run as previous
import torch

r = previous.r
PATHS = previous.PATHS


def restore(weights, width, device):
    """Load a strict copy of each reader, excluding all previous predictions."""
    reader = previous.layer.Reader
    budget = r.size(reader(width, "internal"))
    models = {}
    raw = {}
    for path in PATHS:
        net = r.select(width, path, budget, reader)
        state = {}
        for key, w in net.state_dict().items():
            tag = path + "_" + key.replace(".", "_")
            a = weights[tag]
            if (
                tag in raw
                or a.shape != w.shape
                or a.dtype != np.float32
                or not np.isfinite(a).all()
            ):
                raise ValueError("Invalid or duplicate weight " + tag)
            state[key] = torch.from_numpy(a.copy())
            raw[tag] = a
        net.load_state_dict(state, strict=True)
        models[path] = net.eval().requires_grad_(False).to(device)
    known = {k for k in weights if k.startswith(tuple(p + "_" for p in PATHS))}
    if known != set(raw):
        raise ValueError("Unexpected reader weight")
    raw["params"] = np.array([r.size(v) for v in models.values()])
    np.testing.assert_array_equal(raw["params"], weights["params"])
    return models, raw


@torch.no_grad()
def capture(tail, tok, d, weights, device):
    np.testing.assert_array_equal(d["profiles"], r.src.TRUST)
    lines = r.tokenize(tok, d["testText"].ravel())
    general = r.tokenize(tok, d["general"])
    if (len(lines), len(general)) != (1024, 120):
        raise ValueError("Unexpected transfer panel")
    models, raw = restore(weights, tail.width, device)
    params = [w for net in models.values() for w in net.parameters()]
    versions = [w._version for w in params]
    base, err = r.collect(tail, device, general)
    print("restored", len(models), "frozen readers", flush=True)
    raw = r.evaluate_panel(
        tail,
        tok,
        d,
        device,
        lines,
        general,
        base,
        err,
        models,
        raw,
        diagnostics=previous.drops,
    )
    if versions != [w._version for w in params]:
        raise ValueError("Changed reader parameters")
    raw["channelNorm"] = raw.pop("gate")
    raw["dropLogits"] = raw["dropLogits"].reshape(3, 64, 2, 2, 2, 2, 3, 2)
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    import rtm_repair_memotransfercheck_data as src

    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7967 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7966])
    prior = root / previous.src.file(7946 + j, name).name
    weights = src.io.load(prior, src.PINS[7946 + j])
    info = json.loads(prior.read_text())
    dispatch = root / f"rtm-autoresearch-{6899 + j}-prefix-repair-dispatch-{name}.json"
    src.io.load(dispatch, src.PINS[6899 + j])
    reference = json.loads(dispatch.read_text())
    net, tok, rev, mapped = r.checkpoint.reader(name, path, out)
    ids, prefix = r.checkpoint.alternatives(tok)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or tuple(info["readers"]) != (*PATHS, "disabled")
        or any(
            meta["name"] != name
            or meta["revision"] != rev
            or meta["ids"] != ids
            or meta["prefix"] != prefix
            for meta in (reference, info)
        )
    ):
        raise ValueError("Unexpected frozen model, readers or candidate tokens")
    net.to(device)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(r.Tail(net, ids), tok, d, weights, device)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed backbone parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7966, 7946 + j, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "readers": (*PATHS, "disabled"),
            "layout": "R7966 tools with frozen R7946/47 readers, no training. Same evaluation layout including live edits, two restoration directions, per-slot ablations and general controls. No training traces.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
