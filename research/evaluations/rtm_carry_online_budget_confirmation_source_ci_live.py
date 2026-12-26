"""R5729/30. Three-class CI forecasts from historical and current evidence."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_live as prior
import torch
from torch.nn import functional as F

REG = "823e60e275131eacad4b2b210dd6c0485c912043"
LOCK = "3b54414402161cb47c10be4cd3b53ad3ca5a28e92ed16383ac327f06b03e637b"
RUN = {"qwen": 5729, "gemma": 5730}
SEEDS, METHODS, ARMS, STEPS = prior.SEEDS, prior.METHODS, prior.ARMS, prior.STEPS
BATCH_SEEDS = (572900, 572901, 572902)
FP = torch.float64


def read(path):
    if prior.sha(path) != LOCK:
        raise ValueError("Training data not sealed")
    with np.load(path) as f:
        if int(f["run"]) != 5728 or str(f["registration"]) != REG:
            raise ValueError("Wrong registration")
        x, y = f["x"], f["y"]
    if (
        x.dtype != np.float64
        or x.ndim != 3
        or x.shape[1:] != (2, 8)
        or len(x) < 8
        or not np.isfinite(x).all()
        or (np.abs(x) > 1).any()
        or y.shape != (len(x),)
        or y.dtype.kind not in "iu"
        or not np.isin(y, (0, 1, 2)).all()
    ):
        raise ValueError("Invalid CI examples")
    return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def initialize(seed):
    g = torch.Generator().manual_seed(seed)
    return [
        torch.nn.Parameter(a)
        for a in (
            torch.randn(2, 9, 8, generator=g, dtype=FP) / 3,
            torch.randn(32, 3, generator=g, dtype=FP) * 0.01,
            torch.zeros(3, dtype=FP),
        )
    ]


def batch_indices(n, seed):
    rng = np.random.Generator(np.random.PCG64(BATCH_SEEDS[SEEDS.index(seed)]))
    return rng.integers(n, size=(STEPS, 64))


def write(x, params):
    # R5703 takes reference then peer. Here the historical peer is the first input.
    encoded = torch.cat((x, x.new_ones((len(x), 2, 1))), dim=-1)
    return prior.write(encoded.flip(1), params)


def train(reader, kind, x, y, seed, batch):
    params = initialize(seed)
    optimizer = torch.optim.Adam(params, lr=0.02)
    history = []
    for idx in batch:
        optimizer.zero_grad(set_to_none=True)
        z = write(x[idx], params)
        h = prior.features(reader, z, kind)
        pred = prior.logit(z, h, params)
        loss = F.cross_entropy(pred, y[idx])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        history.append((loss.item(), norm.item()))
        optimizer.step()
    return [v.detach() for v in params], np.array(history)


def _swap(x):
    result = x.clone()
    result[:, 0, [0, 3]] = x[:, 0, [3, 0]]
    return result


@torch.no_grad()
def predict(reader, x, params):
    """Evaluate all controls and undo the duration attribution error."""
    if (
        x.dtype != FP
        or x.ndim != 3
        or x.shape[1:] != (2, 8)
        or not len(x)
        or not torch.isfinite(x).all()
        or (x.abs() > 1).any()
        or len(params) != len(METHODS)
    ):
        raise ValueError("Invalid CI prediction inputs")
    wrong = _swap(x)
    restored = _swap(wrong)
    torch.testing.assert_close(restored, x, rtol=0, atol=0)
    logits, writes, heads = [], [], []
    for j, kind in enumerate(ARMS):
        p = params[j if j < len(METHODS) else 0]
        obs = wrong if kind == "wrongPeer" else (restored if kind == "restored" else x)
        z = write(obs, p)
        if kind == "anchorOff":
            z[..., 1] = 0
        h = prior.features(reader, z, kind)
        logits.append(prior.logit(z, h, p))
        writes.append(z)
        heads.append(h)
    scores, z, h = map(torch.stack, (logits, writes, heads))
    for values, tol in ((scores, 1e-8), (z, 0), (h, 1e-7)):
        if not torch.isfinite(values).all():
            raise ArithmeticError("Nonfinite predictions")
        torch.testing.assert_close(values[-1], values[0], rtol=0, atol=tol)
    torch.testing.assert_close(z[-2, ..., 1], z[0, ..., 1], rtol=0, atol=0)
    torch.testing.assert_close(z[5], z[0], rtol=0, atol=0)
    torch.testing.assert_close(h[4:7], torch.zeros_like(h[4:7]), rtol=0, atol=1e-7)
    return scores, z, h


def one(reader, x, y, seed):
    batch = batch_indices(len(x), seed)
    params, history, seconds = [], [], []
    for method in METHODS:
        start = perf_counter()
        p, loss = train(reader, method, x, y, seed, batch)
        seconds.append(perf_counter() - start)
        history.append(loss)
        params.append(p)
        print(reader.name, seed, method, seconds[-1], loss[-1, 0], flush=True)
    scores, z, h = predict(reader, x[:8], params)
    row = {
        "batch": batch,
        "logits": scores.numpy(),
        "writes": z.numpy(),
        "features": h.numpy(),
        "loss": np.stack(history),
    }
    for j, key in enumerate(("encoder", "weight", "bias")):
        row[key] = torch.stack([p[j] for p in params]).numpy()
    if any(not np.isfinite(v).all() for v in row.values()):
        raise ArithmeticError("Nonfinite model")
    return row, seconds


def run(name, model, path, out):
    x, y = read(path)
    reader = prior.Live(name, model, out)
    rows, seconds = zip(*(one(reader, x, y, s) for s in SEEDS), strict=True)
    arrays = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    z = torch.from_numpy(arrays["writes"][:, 0])
    live = reader.finish(torch.cat((z[0, :3], z[1, 3:6], z[2, 6:])))
    stem = out / f"rtm-autoresearch-{RUN[name]}-confirmation-source-ci_live-{name}.json"
    raw = stem.with_suffix(".npz")
    common = {
        "run": RUN[name],
        "name": name,
        "registration": REG,
        "source": LOCK,
        "steps": STEPS,
        "seeds": SEEDS,
        "batchSeeds": BATCH_SEEDS,
        "methods": METHODS,
        "arms": ARMS,
    }
    full = {**common, **arrays}
    if not raw.exists():
        with raw.open("xb") as f:
            np.savez_compressed(f, **full)
    with np.load(raw) as f:
        if set(full) != set(f.files):
            raise ValueError("Unexpected fields")
        for k, v in full.items():
            np.testing.assert_array_equal(f[k], v)
    doc = dict(
        **common,
        raw=prior.sha(raw),
        live=live,
        seconds=seconds,
        learningRate=0.02,
        gradientClip=1.0,
        trainingRows=len(x),
        parameters=243,
        axes={
            "batch": "seed step draw",
            "logits": "seed arm firstEightRows class",
            "writes": "seed arm firstEightRows channel peer/anchor",
            "features": "seed arm firstEightRows projection",
            "encoder": "seed method peer/anchor input channel",
            "weight": "seed method coefficient class",
            "bias": "seed method class",
            "loss": "seed method step crossEntropy/preclip",
            "seconds": "seed method",
        },
    )
    if not stem.exists():
        with stem.open("x") as f:
            f.write(
                json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))
                + "\n"
            )
    else:
        previous = json.loads(stem.read_text())
        if (
            previous["raw"] != prior.sha(raw)
            or previous["live"]["revision"] != live["revision"]
        ):
            raise ValueError("Live replay mismatch")
    print(prior.sha(stem))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=RUN)
    for field in ("model", "data", "out"):
        p.add_argument(field, type=Path)
    cfg = p.parse_args()
    run(cfg.name, cfg.model, cfg.data, cfg.out)
