"""R7946/47. Train three independent encoders against display-aligned outcomes."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memoparallel_run as r
import rtm_repair_memoseparate_data as src
import rtm_repair_memoseparate_layer as layer
import torch
from rtm_repair_memolearn_tail import Tail

PATHS = (*layer.PATHS, "wide", "statewide")


def loss(path, logits, mass):
    if (
        logits.shape != mass.shape
        or logits.ndim != 2
        or logits.shape[1] != 2
        or len(logits) % 2
    ):
        raise ValueError("Expected display pairs")
    if path != "unpaired":
        logits = 0.5 * (logits[::2] + logits[1::2].flip(-1))
        mass = mass[::2]
    return -(mass * logits.log_softmax(-1)).sum() / mass.sum()


def fit(tail, rec, key, trust, mass, device, steps=80):
    if (
        len(key) % 2
        or not torch.equal(key[::2], -key[1::2])
        or not torch.equal(trust[:, ::2], trust[:, 1::2])
        or not torch.equal(mass[:, ::2], mass[:, 1::2].flip(-1))
    ):
        raise ValueError("Display direction or weight mismatch")
    return r.fit(
        tail, rec, key, trust, mass, device, steps, architecture=layer, loss_fn=loss
    )


def drops(tail, rec, models, keys, device):
    repeated = r.expand(rec)
    trust = r.profiles(keys, device)
    key = keys.repeat(3, 1, 1)
    start = r.clock(device)
    result = torch.stack(
        [models["internal"](tail, repeated, key, trust, drop=i)[0] for i in range(3)], 1
    )
    return {
        "dropTime": np.array(r.clock(device) - start),
        "dropLogits": result.reshape(3, len(keys), 3, 2).cpu().numpy(),
    }


def capture(tail, tok, d, device):
    raw = r.capture(tail, tok, d, device, fit_fn=fit, diagnostics=drops)
    raw["channelNorm"] = raw.pop("gate")
    raw["dropLogits"] = raw["dropLogits"].reshape(3, 64, 2, 2, 2, 2, 3, 2)
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7946 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7945])
    prior = root / f"rtm-autoresearch-{6899 + j}-prefix-repair-dispatch-{name}.json"
    src.io.load(prior, src.PINS[6899 + j])
    info = json.loads(prior.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    ids, prefix = checkpoint.alternatives(tok)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != info["revision"]
        or ids != info["ids"]
    ):
        raise ValueError("Unexpected model")
    net.to(device)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(Tail(net, ids), tok, d, device)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7945, 6899 + j)],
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
            "layout": "Profiles by tool, order, two versions, display, path, label. All seven readers share the frozen state. Three independent live edits batched. General prompts indexed by profile and display, columns disabled error, forced KL, original and forced top. Durations in seconds. Norms measure each modulated four-vector. Drop logits ablate only one encoded slot at a time.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
