"""R6885. Reuse Gemma's fitted binding direction at three fixed magnitudes."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_binding_data as source
import rtm_repair_binding_run as model
import torch

io, PINS = source.io, source.PINS
REG = "549576289db36f040ae9c8bc68ffbd12d6662c30"
LEVELS = (0.0005, 0.01, 0.2)
PRIOR = source.file(6881, "gemma")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-strength-{label}.json"


DEST = file(6885, "run")


def directions(coef):
    length = np.linalg.norm(coef)
    if coef.ndim != 1 or not np.isfinite(length) or length <= 0:
        raise ValueError("Need one nonzero learned direction")
    return torch.from_numpy(
        np.stack([[a * coef / length, -a * coef / length] for a in LEVELS]).astype(
            np.float32
        )
    )


def validate(net, meta, revision, ids):
    i = model.block(net)
    layers = net.model.language_model.layers
    producer = layers[i].self_attn
    if (
        i != 14
        or i != meta["block"]
        or producer.is_kv_shared_layer
        or not producer.store_full_length_kv
        or not layers[i + 1].self_attn.is_kv_shared_layer
        or net.training
        or any(v.requires_grad for v in net.parameters())
        or revision != meta["revision"]
        or ids != meta["ids"]
    ):
        raise ValueError(
            "Expected the frozen Gemma producer upstream of the shared layers"
        )
    return producer.layer_type


@torch.no_grad()
def sweep(net, tokens, ids, sites, weights, refnorm):
    rows = []
    # Keep co-batched tokens identical across both signs and all amplitudes.
    for w in weights.reshape(-1, weights.shape[-1]):
        z, n = model.intervene(net, tokens, ids, sites, w.expand(len(tokens), -1))
        np.testing.assert_allclose(n.numpy(), refnorm, rtol=2e-5, atol=1e-5)
        rows.append(z.numpy())
    return np.stack(rows, axis=1).reshape(len(tokens), len(LEVELS), 2, 2)


def run(path, root, out):
    tic = perf_counter()
    torch.set_num_threads(4)
    dest = out / DEST.name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(root / source.DEST.name, PINS[6879])
    b = io.load(root / PRIOR.name, PINS[6881])
    ref = json.loads((root / PRIOR.name).read_text())
    net, tok, rev, mapped = model.checkpoint.reader("gemma", path, out)
    ids, prefix = model.checkpoint.alternatives(tok)
    kind = validate(net, ref, rev, ids)
    versions = [p._version for p in net.parameters()]
    before = model.ordinary(net, tok)
    weights = directions(b["coef"])
    if a["prompt"].shape != (96, 2, 2) or weights.shape != (3, 2, 1536):
        raise ValueError("Wrong sweep geometry")
    text = a["prompt"].ravel()
    signed = np.empty((384, 3, 2, 2), np.float32)
    seen = []
    start = perf_counter()
    for step, (idx, tokens) in enumerate(model.checkpoint.batches(tok, text)):
        loc = model.sites(tok, text[idx], tokens)
        np.testing.assert_array_equal(loc.numpy(), b["sites"].reshape(384, 4)[idx])
        signed[idx] = sweep(
            net, tokens, ids, loc, weights, b["norm"].reshape(384, 4)[idx]
        )
        seen.extend(idx)
        if step % 4 == 0 or len(seen) == 384:
            print("writes", len(seen), round(perf_counter() - tic, 2), flush=True)
    elapsed = perf_counter() - start
    np.testing.assert_array_equal(np.sort(seen), np.arange(384))
    after = model.ordinary(net, tok)
    if (
        versions != [p._version for p in net.parameters()]
        or not np.isfinite(signed).all()
    ):
        raise ValueError("Parameters changed or invalid output")
    io.save(
        dest,
        {
            "run": 6885,
            "registration": REG,
            "sources": [PINS[n] for n in (6879, 6881)],
            "name": "gemma",
            "revision": rev,
            "mapped": mapped,
            "ids": ids,
            "prefix": prefix,
            "block": 14,
            "layerType": kind,
            "levels": LEVELS,
            "seconds": perf_counter() - tic,
            "sweepSeconds": elapsed,
            "layout": "Frozen R6881 direction. Signed logits for 48 training then 48 development tickets by role, placement, magnitude, sign, option. No new fitting or evaluation labels.",
        },
        {
            "signed": signed.reshape(96, 2, 2, 3, 2, 2),
            "directions": weights.numpy(),
            "ordinaryError": (before - after).abs().amax(-1).numpy(),
            "ordinaryFirst": before.argmax(-1).numpy(),
            "ordinaryLast": after.argmax(-1).numpy(),
        },
    )


if __name__ == "__main__":
    run(*(Path(s) for s in sys.argv[1:]))
