"""R7805/06. Learn a display reversal from historical states and replay once per new display."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memofield_data as src
import rtm_repair_memofield_layer as layer
import rtm_repair_memointent_run as original
import torch
from rtm_repair_memolearn_run import collect
from rtm_repair_memolearn_tail import Tail


def unpad(x):
    return [
        t[:n].tolist() for t, n in zip(x["queryTokens"], x["queryLength"], strict=True)
    ]


def controls(tail, tok, train, lines, device):
    tokens = [list(tok(str(s), add_special_tokens=True).input_ids) for s in lines]
    test, err = collect(tail, device, tokens)
    edited = layer.estimate(tail, train, test, layer.weights(train, test))

    # The control uses the complete vocabulary, with the checkpoint's cap.
    def project(h):
        y = tail.head(h)
        return tail.cap * (y / tail.cap).tanh() if tail.cap else y

    a, b = project(test["final"]), project(edited)
    y, z = a.double().log_softmax(-1), b.double().log_softmax(-1)
    return torch.stack(
        [(y.exp() * (y - z)).sum(-1), a.argmax(-1), b.argmax(-1)], 1
    ).cpu().numpy(), err


def transfer(tail, device, d, train, raw, tok):
    x, etr = collect(tail, device, unpad(train))
    print("training history", len(x["h"]), flush=True)
    y, ete = collect(tail, device, unpad(raw))

    def compare(v, trace):
        return abs(v["logits"].cpu().numpy() - trace["logits"].reshape(-1, 3, 2)[:, 1])

    err = np.stack([compare(x, train), compare(y, raw)])
    if err.max() > 0.003:
        raise ValueError(f"Repeat disagreement {err.max()}")
    # The target-side rows have no cross-query normalization or pooling.
    w = layer.weights(x, y)
    outputs = torch.stack(
        [tail.project(layer.estimate(tail, x, y, w, i)) for i in range(4)], 1
    )
    force, ctrl = controls(tail, tok, x, d["general"], device)
    raw.update(
        kernel=w.cpu().numpy(),
        replaced=outputs.cpu().numpy(),
        force=force,
        replayError=np.concatenate([etr, ete, ctrl]),
        repeatError=err,
    )
    for prefix, v in (("train", x), ("test", y)):
        for k, key in (
            ("H", "h"),
            ("Skip", "skip"),
            ("Base", "logits"),
            ("Aux", "aux"),
        ):
            raw[prefix + k] = v[key].cpu().numpy()
    print("verified", err.max(), raw["replayError"].max(), flush=True)
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7805 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7804])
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
    train = src.io.load(root / src.old.file(7787 + j, name).name, src.PINS[7787 + j])
    raw = original.capture(
        net, tok, ids, {"texts": d["texts"], "general": d["general"]}, device
    )
    raw = transfer(Tail(net, ids), device, d, train, raw, tok)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7804, 6899 + j, 7787 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Past order deltas estimated on R7786 only. Replaced logits are full, MLP only, skip only and incoherent pairing. Force is KL then original and forced top. Mid and final are per isolated phrase. Logits by item, language, request, order, write (positive, disabled, negative), answer token. General controls are off error, KL, original and forced top token. Times in seconds per batch, after row count and token length.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
