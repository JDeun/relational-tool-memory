"""R6845/46. Fit a two-depth residual from old within-pair priority differences."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_impulse_run as base
import rtm_repair_pairwrite_data as src
import torch

io, PINS = src.io, src.PINS


def fit(gradient, pairs):
    if (
        gradient.ndim != 5
        or gradient.shape[:4] != (48, 2, 2, 2)
        or not np.isfinite(gradient).all()
        or pairs.shape != (24, 2)
        or pairs.dtype.kind not in "iu"
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
    ):
        raise ValueError("Bad training pairs")
    raw = base.placed(gradient).reshape(48, -1)
    delta = (raw[pairs[:, 0]] - raw[pairs[:, 1]]) / 2
    scale = np.linalg.norm(delta) / np.sqrt(24)
    if not scale > 0:
        raise ValueError("No difference between paired requests")
    x = delta / scale
    b = x.T @ np.linalg.solve(x @ x.T + np.eye(24), np.ones(24))
    if np.linalg.norm(b) < 1e-12:
        raise ValueError("Degenerate direction")
    return {
        "scale": np.asarray(scale),
        "coef": b.reshape(gradient.shape[-2:]),
        "offset": np.asarray((raw @ b).mean() / scale),
    }


@torch.no_grad()
def ordinary(net, tok):
    return torch.cat(
        [
            net(
                input_ids=tok(s, return_tensors="pt").input_ids,
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .clone()
            for s in src.ORDINARY
        ]
    )


def run(name, model, root, out):
    torch.set_num_threads(4)
    tic = perf_counter()
    j = src.MODELS.index(name)
    n = 6845 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = io.load(root / src.DEST.name, PINS[6844])
    path = root / base.src.file(6836 + j, name).name
    previous = io.load(path, PINS[6836 + j])
    result = fit(previous["gradient"][48:], data["trainPairs"])
    net, tok, rev, mapped = checkpoint.reader(name, model, out)
    ref = json.loads(path.read_text())
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != ref["revision"]
        or base.src.SCALE != ref["relativeNorm"]
    ):
        raise ValueError("Backbone or write scale changed")
    versions = [p._version for p in net.parameters()]
    ids, prefix = checkpoint.alternatives(tok)
    text = data["prompt"].ravel()
    if ids != ref["ids"] or len(text) != 192:
        raise ValueError("Unexpected input")
    start = ordinary(net, tok)
    before = perf_counter()
    rows = {}
    seen = []
    for step, (idx, tokens) in enumerate(checkpoint.batches(tok, text)):
        vals = base.gradient(net, tokens, ids)
        for k, v in zip(("base", "norm", "gradient"), vals, strict=True):
            if k not in rows:
                rows[k] = np.empty((192, *v.shape[1:]), v.dtype)
            rows[k][idx] = v
        seen.extend(idx)
        if step % 8 == 0:
            print("gradient", len(seen), round(perf_counter() - tic, 2), flush=True)
    np.testing.assert_array_equal(np.sort(seen), np.arange(192))
    mid = perf_counter()
    rows["signed"] = np.empty((192, 2, 2), np.float32)
    seen = []
    for step, (idx, tokens) in enumerate(checkpoint.batches(tok, text)):
        rows["signed"][idx] = base.apply(
            net, tokens, ids, rows["norm"][idx], result["coef"]
        )
        seen.extend(idx)
        if step % 8 == 0:
            print("write", len(seen), round(perf_counter() - tic, 2), flush=True)
    np.testing.assert_array_equal(np.sort(seen), np.arange(192))
    end = perf_counter()
    stop = ordinary(net, tok)
    result.update({k: v.reshape(48, 2, 2, *v.shape[1:]) for k, v in rows.items()})
    result.update(
        ordinaryError=(start - stop).abs().amax(-1).numpy(),
        ordinaryFirst=start.argmax(-1).numpy(),
        ordinaryLast=stop.argmax(-1).numpy(),
    )
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Parameters changed or bad result")
    io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [PINS[6844], PINS[6836 + j]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "seconds": perf_counter() - tic,
            "gradientSeconds": mid - before,
            "signedSeconds": end - mid,
            "relativeNorm": base.src.SCALE,
            "ids": ids,
            "prefix": prefix,
            "layout": "Shared supervised direction trained on historical labels. New results by ticket, role and placement. Signed logits add intervention sign then option. Bypass errors are max absolute drift across full token vocabulary per ordinary input.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
