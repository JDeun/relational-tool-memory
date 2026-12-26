"""R5759/60. Fit class memory at the frozen block and save blind replay logits."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_layer as layer
import torch
from rtm_carry_online_budget_confirmation_source_live import Live

REG = "f7ca83028a591b1a7ca982d4a8ae65d9d1c241ab"
LOCK = "8b0b2554620059e574499da7aa5ca085620b83864a8348eed77cfdcedc2474d8"
SEEDS = (570300, 570301, 570302)
BATCH = (575900, 575901, 575902)
RUN = {"qwen": 5759, "gemma": 5760}
ARMS = (*layer.METHODS, "off", "rotated", "restored")
SIZES = (572, 730, 739)
TENSORS = ("relation", "query", "base", "rotated", "restored")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    if sha(path) != LOCK:
        raise ValueError("Unknown inputs")
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(TENSORS) | {
            "run",
            "registration",
            "training",
            "sources",
            "sizes",
            "flows",
            "trainY",
        }:
            raise ValueError("Unexpected model inputs")
        if (
            tuple(f["sizes"]) != SIZES
            or str(f["registration"]) != REG
            or int(f["run"]) != 5758
        ):
            raise ValueError("Source mismatch")
        y = f["trainY"]
        if y.shape != (572,) or not np.isin(y, (0, 1, 2)).all():
            raise ValueError("Training rows")
        parts = []
        for name, suffix in zip(
            TENSORS, ((3, 16), (16,), (3,), (3, 16), (3, 16)), strict=True
        ):
            x = f[name]
            if (
                x.dtype != np.float64
                or x.shape != (sum(SIZES), *suffix)
                or not np.isfinite(x).all()
            ):
                raise ValueError("Invalid inputs")
            parts.append(torch.from_numpy(x))
    torch.testing.assert_close(parts[0], parts[-1], rtol=0, atol=1e-14)
    return parts, y


def batches(i):
    return np.random.Generator(np.random.PCG64(BATCH[i])).integers(
        572, size=(layer.STEPS, layer.BATCH_SIZE)
    )


@torch.no_grad()
def predict(reader, parts, params):
    relation, query, base, rotated, restored = parts
    groups = []
    for j, kind in enumerate(ARMS):
        c = (
            rotated
            if kind == "rotated"
            else restored
            if kind == "restored"
            else relation
        )
        method = "hidden" if kind in ("rotated", "restored") else kind
        p = params[j] if j < len(layer.METHODS) else params[0]
        batches = []
        for i in range(0, len(c), 32):
            r = slice(i, i + 32)
            batches.append(layer.forward(reader, c[r], query[r], base[r], p, method))
        groups.append([torch.cat(t) for t in zip(*batches, strict=True)])
    arrays = {}
    for k, t in zip(
        ("logits", "writes", "features"), zip(*groups, strict=True), strict=True
    ):
        values = torch.stack(t, dim=1)
        torch.testing.assert_close(values[:, 0], values[:, -1], atol=1e-8, rtol=0)
        arrays[k] = values.numpy()
    return arrays


def fit_predict(reader, parts, labels, i):
    n = SIZES[0]
    batch = batches(i)
    params, history, seconds = [], [], []
    for kind in layer.METHODS:
        start = perf_counter()
        p, h = layer.fit(
            reader, *(x[:n] for x in parts[:3]), labels, batch, SEEDS[i], kind
        )
        seconds.append(perf_counter() - start)
        print(reader.name, SEEDS[i], kind, round(seconds[-1], 2), flush=True)
        params.append(p)
        history.append(h)
    start = perf_counter()
    arrays = predict(reader, [x[n:] for x in parts], params)
    seconds.append(perf_counter() - start)
    print(reader.name, SEEDS[i], "forecast", round(seconds[-1], 2), flush=True)
    arrays.update(
        encoder=torch.stack([p[0] for p in params]).numpy(),
        weight=torch.stack([p[1] for p in params]).numpy(),
        history=np.stack(history),
        batch=batch,
    )
    return arrays, seconds


def run(name, model, data, out):
    parts, y = read(data)
    out.mkdir(parents=True, exist_ok=True)
    dest = (
        out / f"rtm-autoresearch-{RUN[name]}-confirmation-source-ci_class-{name}.json"
    )
    raw = dest.with_suffix(".npz")
    if raw.exists() or dest.exists():
        raise FileExistsError("Use a fresh output directory")
    reader = Live(name, model, out)
    rows, times = zip(
        *(fit_predict(reader, parts, y, i) for i in range(3)), strict=True
    )
    arrays = {
        k: np.stack(
            [r[k] for r in rows], axis=1 if k in ("logits", "writes", "features") else 0
        )
        for k in rows[0]
    }
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ArithmeticError("Nonfinite output")
    sample = arrays["writes"][np.arange(8) + 100, np.arange(8) % 3, 0, np.arange(8) % 3]
    live = reader.finish(torch.from_numpy(sample))
    common = {
        "run": RUN[name],
        "registration": REG,
        "name": name,
        "inputDigest": LOCK,
        "seeds": SEEDS,
        "batchSeeds": BATCH,
        "arms": ARMS,
        "sizes": SIZES,
        "parameters": 272,
        "steps": 48,
    }
    if sha(data) != LOCK:
        raise ValueError("Input changed")
    with raw.open("xb") as f:
        np.savez_compressed(f, **common, **arrays)
    with np.load(raw, allow_pickle=False) as f:
        for k, a in arrays.items():
            np.testing.assert_array_equal(f[k], a)
    doc = {
        **common,
        "live": live,
        "seconds": times,
        "raw": sha(raw),
        "axes": {
            "logits/writes/features": "evaluation row, seed, arm, class, then vector axes",
            "seconds": "seed, five fit methods followed by all evaluation arms",
            "history": "seed method step then cross-entropy and preclip norm",
            "encoder": "seed method channel input projection",
            "batch": "seed step draw",
        },
    }
    with dest.open("x") as f:
        f.write(
            json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))
            + "\n"
        )
    print(sha(dest), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
