"""R5721/22. Learn next-event agreement from two ordered three-bit traces."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_live as prior
import torch

REG = "d6abff95200d8aaf8d8ef9b88d860961f2ad6801"
LOCK = "e53f894743380248b5cefd25709c827f0919e55e86fa1c322b0ebcc5d687edc5"
RUN = {"qwen": 5721, "gemma": 5722}
SEEDS, METHODS, ARMS, STEPS = prior.SEEDS, prior.METHODS, prior.ARMS, prior.STEPS
CATALOG = np.array(list(np.ndindex(*([2] * 6)))).reshape(64, 2, 3)
# The first two target bits have place values four and two in the row index.
_INDEX = np.arange(64)
DONOR = _INDEX ^ (6 * (((_INDEX >> 2) ^ (_INDEX >> 1)) & 1))


def read(path):
    if prior.sha(path) != LOCK:
        raise ValueError("Training data not sealed")
    with np.load(path) as f:
        if int(f["run"]) != 5720 or str(f["registration"]) != REG:
            raise ValueError("Wrong registration")
        c, n, hits = (f[k] for k in ("catalog", "counts", "hits"))
    if (
        any(a.dtype.kind not in "iu" for a in (c, n, hits))
        or not np.array_equal(c, CATALOG)
        or n.shape != (64,)
        or hits.shape != (64,)
        or (n <= 0).any()
        or (n > 4096).any()
        or n.sum() != 4096
        or (hits < 0).any()
        or (hits > n).any()
    ):
        raise ValueError("Invalid temporal training observations")
    return tuple(torch.tensor(a, dtype=prior.FP) for a in (c, n, hits))


@torch.no_grad()
def predict(reader, c, models):
    """Swap the first two target events, then undo the swap on the altered trace."""
    wrong = c.clone()
    wrong[:, 1] = c[:, 1, [1, 0, 2]]
    corrected = wrong.clone()
    corrected[:, 1] = wrong[:, 1, [1, 0, 2]]
    torch.testing.assert_close(wrong, c[DONOR], rtol=0, atol=0)
    torch.testing.assert_close(corrected, c, rtol=0, atol=0)
    logits, writes, heads = [], [], []
    for j, kind in enumerate(ARMS):
        p = models[j if j < len(METHODS) else 0]
        obs = wrong if kind == "wrongPeer" else (corrected if kind == "restored" else c)
        z = prior.write(prior.encode(obs), p)
        if kind == "anchorOff":
            z[..., 1] = 0
        h = prior.features(reader, z, kind)
        logits.append(prior.logit(z, h, p))
        writes.append(z)
        heads.append(h)
    x, z, h = map(torch.stack, (logits, writes, heads))
    for values, tol in ((x, 1e-8), (z, 0), (h, 1e-7)):
        torch.testing.assert_close(values[-2], values[0, DONOR], rtol=0, atol=tol)
        torch.testing.assert_close(values[-1], values[0], rtol=0, atol=tol)
    torch.testing.assert_close(z[5], z[0], rtol=0, atol=0)
    torch.testing.assert_close(h[4:7], torch.zeros_like(h[4:7]), rtol=0, atol=1e-7)
    return x, z, h


def one(reader, c, n, hits, seed):
    params, history, times = [], [], []
    for method in METHODS:
        start = perf_counter()
        p, loss = prior.train(reader, method, c, n, hits, seed)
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
    reader = prior.Live(name, model, out)
    rows, seconds = zip(*(one(reader, c, n, hits, s) for s in SEEDS), strict=True)
    arrays = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    z = torch.from_numpy(arrays["writes"][:, 0])
    live = reader.finish(
        torch.cat((z[0, [0, 1, 17]], z[1, [8, 14, 22]], z[2, [15, 35]]))
    )
    stem = (
        out
        / f"rtm-autoresearch-{RUN[name]}-confirmation-source-order_temporal_live-{name}.json"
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
    full = {**common, **arrays, "catalog": c.numpy(), "donor": DONOR}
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
        axes={
            "logits": "seed arm tracePair",
            "writes": "seed arm tracePair channel target/sentinel",
            "features": "seed arm tracePair projection",
            "encoder": "seed method target/sentinel input channel",
            "weight": "seed method 32 coefficients",
            "bias": "seed method",
            "loss": "seed method step BCE/preclip",
            "catalog": "tracePair sentinel/target time",
            "donor": "tracePair after swapping target times 0 and 1",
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
