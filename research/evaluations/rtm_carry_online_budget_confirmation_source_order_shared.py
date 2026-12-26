"""R5707/08. Pool one shared per-pair read over an arbitrary list of witnesses."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_live as prev
import torch
from torch.nn import functional as F

REG = "ebd84bac6390d2c3cea20525548d91d59a3e4ecf"
RUN = {"qwen": 5707, "gemma": 5708}
FP, SEEDS, METHODS, ARMS = prev.FP, prev.SEEDS, prev.METHODS, prev.ARMS
BITS = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=FP)


def encode(x):
    if x.ndim != 2 or x.shape[1] != 2 or not ((x == 0) | (x == 1)).all():
        raise ValueError("Missing reference or peer witness")
    return torch.stack((2 * x.to(FP) - 1, torch.ones_like(x, dtype=FP)), -1)


def index(c):
    if (
        c.ndim != 3
        or c.shape[1] != 2
        or not c.shape[-1]
        or not ((c == 0) | (c == 1)).all()
    ):
        raise ValueError("Malformed co-change history")
    return (2 * c[:, 0] + c[:, 1]).long()


def initialize(seed):
    g = torch.Generator().manual_seed(seed)
    return [
        torch.nn.Parameter(t)
        for t in (
            torch.randn(2, 2, 8, dtype=FP, generator=g) / 2**0.5,
            0.01 * torch.randn(32, dtype=FP, generator=g),
            torch.zeros((), dtype=FP),
        )
    ]


def score(reader, params, kind):
    bits = BITS.clone()
    if kind == "wrongPeer":
        bits[:, 1] = 1 - bits[:, 1]
    if kind == "restored":
        bits[:, 1] = 1 - bits[:, 1]
        bits[:, 1] = BITS[:, 1]
    z = prev.write(encode(bits), params)
    if kind == "anchorOff":
        z = z.clone()
        z[..., 1] = 0
    h = prev.features(reader, z, kind)
    part = torch.cat((z.flatten(1) / 0.1, h), dim=1) @ params[1]
    return part, z, h


def train(reader, kind, c, n, hits, seed):
    keep = n > 0
    order = index(c[keep])
    y = hits[keep] / n[keep]
    weights = n[keep] / n.sum()
    params = initialize(seed)
    optimizer = torch.optim.Adam(params, lr=0.02)
    curve = []
    for _ in range(prev.STEPS):
        optimizer.zero_grad(set_to_none=True)
        part, _, _ = score(reader, params, kind)
        logits = part[order].sum(-1) + params[2]
        loss = F.binary_cross_entropy_with_logits(
            logits, y, weight=weights, reduction="sum"
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        curve.append((loss.item(), norm.item()))
        optimizer.step()
    return [v.detach() for v in params], np.array(curve)


def one(reader, c, n, hits, seed):
    params, history, times = [], [], []
    for method in METHODS:
        t = perf_counter()
        p, loss = train(reader, method, c, n, hits, seed)
        times.append(perf_counter() - t)
        params.append(p)
        history.append(loss)
        print(reader.name, seed, method, times[-1], loss[-1, 0], flush=True)
    with torch.no_grad():
        values = [
            score(reader, params[j if j < 5 else 0], arm) for j, arm in enumerate(ARMS)
        ]
        part, z, h = [torch.stack(t) for t in zip(*values, strict=True)]
    torch.testing.assert_close(part[0], part[-1], rtol=0, atol=1e-8)
    torch.testing.assert_close(part[0, [1, 0, 3, 2]], part[-2], rtol=0, atol=1e-8)
    torch.testing.assert_close(z[0], z[-1], rtol=0, atol=0)
    row = {
        "parts": part.numpy(),
        "writes": z.numpy(),
        "features": h.numpy(),
        "loss": np.stack(history),
    }
    for i, k in enumerate(("encoder", "weight", "bias")):
        row[k] = torch.stack([p[i] for p in params]).numpy()
    if any(not np.isfinite(t).all() for t in row.values()):
        raise ArithmeticError("Nonfinite pooled reader")
    return row, times


def run(name, model, path, out):
    c, n, hits = prev.read(path)
    reader = prev.Live(name, model, out)
    rows, seconds = zip(*(one(reader, c, n, hits, s) for s in SEEDS), strict=True)
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    z = torch.from_numpy(arrays["writes"][:, 0])
    live = reader.finish(torch.cat((z[0, :4], z[1, :2], z[2, 2:])))
    path = (
        out
        / f"rtm-autoresearch-{RUN[name]}-confirmation-source-order_shared-{name}.json"
    )
    raw = path.with_suffix(".npz")
    common = {
        "run": RUN[name],
        "name": name,
        "registration": REG,
        "source": prev.LOCK,
        "seeds": SEEDS,
        "steps": prev.STEPS,
        "arms": ARMS,
        "methods": METHODS,
        "lr": 0.02,
        "clip": 1.0,
    }
    full = {**common, **arrays, "bits": BITS.numpy()}
    if not raw.exists():
        with raw.open("xb") as f:
            np.savez_compressed(f, **full)
    with np.load(raw) as f:
        if set(f.files) != set(full):
            raise ValueError("Archive fields differ")
        for k, v in full.items():
            np.testing.assert_array_equal(f[k], v)
    doc = dict(
        **common,
        raw=prev.sha(raw),
        live=live,
        seconds=seconds,
        axes={
            "parts": "seed arm witnessType, sum then add a single bias",
            "writes": "seed arm witnessType channel peer/reference",
            "features": "seed arm witnessType projection",
            "encoder": "seed method peer/reference input channel",
            "loss": "seed method step BCE/preclip",
            "weight": "seed method 32 coefficients",
            "bias": "seed method",
            "bits": "witnessType reference/peer",
        },
    )
    if not path.exists():
        with path.open("x") as f:
            f.write(
                json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
                + "\n"
            )
    other = json.loads(path.read_text())
    if doc["raw"] != other["raw"] or live["revision"] != other["live"]["revision"]:
        raise ArithmeticError("Live replay mismatch")
    print(prev.sha(path))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=RUN)
    for field in ("model", "data", "out"):
        p.add_argument(field, type=Path)
    cfg = p.parse_args()
    run(cfg.name, cfg.model, cfg.data, cfg.out)
