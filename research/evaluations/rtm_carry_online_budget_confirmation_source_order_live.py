"""R5703/04. Learn co-change from paired transformation histories in a frozen block."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from rtm_carry_online_budget_confirmation_source_live import Live
from torch.nn import functional as F

REG = "e5ba5797e7438deb46f34a3ac949afdba01bfdf4"
LOCK = "120da682f86d3c33cce95980f2e314eea01e0c89b30a55e6aeaa592d30d8b9ce"
RUN = {"qwen": 5703, "gemma": 5704}
SEEDS = (570300, 570301, 570302)
METHODS = ("hidden", "preMLP", "coefficients", "direct", "main")
ARMS = (*METHODS, "jointOff", "anchorOff", "wrongPeer", "restored")
STEPS = 96
FP = torch.float64


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    if sha(path) != LOCK:
        raise ValueError("Training data not sealed")
    with np.load(path) as f:
        if int(f["run"]) != 5702 or str(f["registration"]) != REG:
            raise ValueError("Wrong registration")
        c = torch.tensor(f["catalog"], dtype=FP)
        n = torch.tensor(f["counts"], dtype=FP)
        hits = torch.tensor(f["hits"], dtype=FP)
    if (
        c.shape != (36, 2, 3)
        or not ((c == 0) | (c == 1)).all()
        or int(n.sum()) != 576
        or int(hits.sum()) != 288
        or int((n > 0).sum()) != 24
    ):
        raise ValueError("Wrong co-change observations")
    return c, n, hits


def encode(c):
    if c.ndim != 3 or c.shape[1:] != (2, 3) or not ((c == 0) | (c == 1)).all():
        raise ValueError("Expected paired precedence records")
    return torch.cat((2 * c.to(FP) - 1, torch.ones((len(c), 2, 1), dtype=FP)), dim=-1)


def initialize(seed):
    g = torch.Generator().manual_seed(seed)
    return [
        torch.nn.Parameter(x)
        for x in (
            torch.randn(2, 4, 8, generator=g, dtype=FP) / 2,
            0.01 * torch.randn(32, generator=g, dtype=FP),
            torch.zeros((), dtype=FP),
        )
    ]


def write(x, params):
    # Column 0 is the peer record, column 1 the reference record.
    return (
        0.15 * torch.stack((x[:, 1] @ params[0][0], x[:, 0] @ params[0][1]), -1).tanh()
    )


def features(reader, z, kind):
    if kind == "direct":
        p, a = (z / 0.1).unbind(-1)
        return torch.cat((p * a, (p + a) / (2**0.5)), dim=1)
    if kind in ("main", "jointOff"):
        return torch.zeros((len(z), 16), dtype=FP)
    return reader.features(z, kind if kind in METHODS[:3] else "hidden")


def logit(z, h, params):
    return torch.cat((z.flatten(1) / 0.1, h), 1) @ params[1] + params[2]


def train(reader, kind, c, n, hits, seed):
    idx = n > 0
    x = encode(c[idx])
    y = hits[idx] / n[idx]
    weights = n[idx] / n.sum()
    params = initialize(seed)
    optimizer = torch.optim.Adam(params, lr=0.02)
    history = []
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        z = write(x, params)
        h = features(reader, z, kind)
        pred = logit(z, h, params)
        loss = F.binary_cross_entropy_with_logits(
            pred, y, weight=weights, reduction="sum"
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        history.append((loss.item(), norm.item()))
        optimizer.step()
    return [v.detach() for v in params], np.array(history)


@torch.no_grad()
def predict(reader, c, models):
    # A controlled source attribution error replaces just the peer record.
    wrong = c.clone()
    donor = torch.arange(len(c)).reshape(-1, 6).roll(-1, dims=1).ravel()
    wrong[:, 1] = c[donor, 1]
    corrected = wrong.clone()
    corrected[:, 1] = c[:, 1]
    logits, writes, heads = [], [], []
    for j, kind in enumerate(ARMS):
        p = models[j if j < len(METHODS) else 0]
        obs = wrong if kind == "wrongPeer" else (corrected if kind == "restored" else c)
        z = write(encode(obs), p)
        if kind == "anchorOff":
            z[..., 1] = 0
        h = features(reader, z, kind)
        logits.append(logit(z, h, p))
        writes.append(z)
        heads.append(h)
    x, z, h = map(torch.stack, (logits, writes, heads))
    torch.testing.assert_close(x[-1], x[0], rtol=0, atol=1e-8)
    torch.testing.assert_close(x[-2], x[0, donor], rtol=0, atol=1e-8)
    torch.testing.assert_close(z[-1], z[0], rtol=0, atol=0)
    return x, z, h


def one(reader, c, n, hits, seed):
    params, history, times = [], [], []
    for method in METHODS:
        start = perf_counter()
        p, loss = train(reader, method, c, n, hits, seed)
        times.append(perf_counter() - start)
        history.append(loss)
        params.append(p)
        print(reader.name, seed, method, times[-1], loss[-1, 0], flush=True)
    x, z, h = predict(reader, c, params)
    row = {
        "logits": x.numpy(),
        "writes": z.numpy(),
        "features": h.numpy(),
        "loss": np.stack(history),
    }
    for i, k in enumerate(("encoder", "weight", "bias")):
        row[k] = torch.stack([p[i] for p in params]).numpy()
    if any(not np.isfinite(a).all() for a in row.values()):
        raise ArithmeticError("Nonfinite model")
    return row, times


def run(name, model, path, out):
    c, n, hits = read(path)
    reader = Live(name, model, out)
    rows, seconds = zip(*(one(reader, c, n, hits, s) for s in SEEDS), strict=True)
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    z = torch.from_numpy(arrays["writes"][:, 0])
    live = reader.finish(
        torch.cat((z[0, [0, 1, 17]], z[1, [8, 14, 22]], z[2, [15, 35]]))
    )
    stem = (
        out / f"rtm-autoresearch-{RUN[name]}-confirmation-source-order_live-{name}.json"
    )
    raw = stem.with_suffix(".npz")
    common = {
        "run": RUN[name],
        "name": name,
        "registration": REG,
        "source": LOCK,
        "steps": STEPS,
        "seeds": SEEDS,
        "methods": METHODS,
        "arms": ARMS,
    }
    full = {**common, **arrays, "catalog": c.numpy()}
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
        raw=sha(raw),
        live=live,
        seconds=seconds,
        learningRate=0.02,
        gradientClip=1.0,
        axes={
            "logits": "seed arm inputPair",
            "writes": "seed arm inputPair channel peer/reference",
            "features": "seed arm inputPair projection",
            "encoder": "seed method peer/reference input channel",
            "weight": "seed method 32 coefficients",
            "bias": "seed method",
            "loss": "seed method step BCE/preclip",
            "catalog": "inputPair reference/peer bit",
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
            previous["raw"] != sha(raw)
            or previous["live"]["revision"] != live["revision"]
        ):
            raise ValueError("Live replay mismatch")
    print(sha(stem))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=RUN)
    for field in ("model", "data", "out"):
        p.add_argument(field, type=Path)
    cfg = p.parse_args()
    run(cfg.name, cfg.model, cfg.data, cfg.out)
