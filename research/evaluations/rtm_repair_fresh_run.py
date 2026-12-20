"""R6097/98. Frozen two-sign writes on previously unseen operations."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_fit as fit
import torch

reader = fit.reader
io = reader.io
REG = "1dbd6317012523d28d6b0bf65893b39792055f38"
SOURCE = "d8d988d84df76be5d7af4319a0349029d337696904649e59f37ea4d4f46a1d60"


@torch.no_grad()
def run(
    name,
    model,
    path,
    out,
    *,
    start_id=6097,
    tag="fresh",
    registration=REG,
    source=SOURCE,
    extra=None,
):
    torch.set_num_threads(4)
    i = {"qwen": 0, "gemma": 1}[name]
    dest = out / f"rtm-autoresearch-{start_id + i}-prefix-repair-{tag}-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(path, source)
    m = json.loads(path.read_text())
    if (
        m["registration"] != registration
        or a["prompts"].shape != (12, 6, 2)
        or "train" in a
    ):
        raise ValueError("Unexpected input")
    net, tok, revision, mapped = reader.capture.read.reader(name, model, out)
    if (
        revision != m["revisions"][i]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Backbone should be unchanged")
    versions = [p._version for p in net.parameters()]
    before = reader.capture.read.ordinary(net, tok)
    ordinary = reader.ordinary.prompts().ravel()
    prompts, inverse = np.unique(
        np.concatenate([a["prompts"].ravel(), ordinary]), return_inverse=True
    )
    start = perf_counter()
    meta, rows = reader.capture.capture(
        net, tok, {"prompts": prompts, "records": np.array(["Error:"])}, name
    )
    captured = perf_counter() - start
    index = inverse[:144].reshape(12, 6, 2)

    def read(idx):
        return fit.adapter.TwoWrites(
            net, name, {k: rows[k][idx] for k in reader.FIELDS}, meta
        )

    w = read(index[:, 2:].reshape(48, 2))
    directions = torch.from_numpy(a[name + "_directions"])
    signals, broken, restored = [
        torch.from_numpy(fit.memory(a, rows, index, b)).float()
        for b in (False, True, False)
    ]
    torch.testing.assert_close(signals, -broken, atol=1e-6, rtol=0)
    start = perf_counter()
    logits, states, gap, ratio = fit.intervene(w, signals, broken, directions, restored)
    elapsed = perf_counter() - start
    # Pair two unrelated questions with the first two current records per pair.
    general = read(inverse[144:].reshape(24, 2))
    shifted = fit.inputs(
        general, signals.reshape(12, 4, 2)[:, :2].reshape(24, 2), directions
    )
    ordinary_metrics = reader.ordinary.measure(
        general.raw.numpy(),
        general.read(general.x)[1].numpy(),
        general.read(shifted)[1].numpy(),
    )
    if ordinary_metrics["flipCount"][1] or ordinary_metrics["maxLogit"][1] > 1e-3:
        raise ValueError("Off condition changed ordinary choice")
    details, arrays = (
        ({}, {})
        if extra is None
        else extra(
            a,
            rows,
            index,
            inverse,
            w,
            general,
            signals,
            broken,
            restored,
            directions,
            logits,
        )
    )
    selected = [0, 15, 36, 47]
    strings = a["prompts"][:, 2:].reshape(48, 2)[selected].ravel()
    checks = []
    for j, z in ((0, signals), (4, broken)):
        u = fit.inputs(w, z, directions)[selected].flatten(0, 1).numpy()
        ref = logits[j, selected].flatten(0, 1).numpy()
        ids, errs = fit.adapter.tail.live(
            net, tok, strings, np.stack([u, u]), np.stack([ref, ref]), w.ids
        )
        checks.append([len(set(ids)), max(errs)])
    if min(t[0] for t in checks) < 1 or max(t[1] for t in checks) > 1e-3:
        raise ValueError("Full-model mismatch")
    if versions != [p._version for p in net.parameters()] or not torch.equal(
        before, reader.capture.read.ordinary(net, tok)
    ):
        raise ValueError("Backbone changed")
    io.save(
        dest,
        {
            "run": start_id + i,
            "name": name,
            "registration": registration,
            "source": source,
            "revision": revision,
            "ordinary": [len(before), 0],
            "live": checks,
            "captureTime": captured,
            "interventionTime": elapsed,
            "offGap": gap,
            "ratio": ratio,
            "unique": len(prompts),
            "mapped": mapped,
            "layout": "R6082 logits order. Both histories and four incidents per pair. Original, reversed and restored states.",
            **meta,
            **details,
        },
        {
            "reverse": inverse,
            "signals": signals.numpy(),
            "states": states,
            "written": logits.numpy(),
            **arrays,
            **{k: rows[k] for k in (*reader.FIELDS, "tokens", "lengths")},
            **{"general_" + k: v for k, v in ordinary_metrics.items()},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
