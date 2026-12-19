"""R1776. Measure association between contrast norm products and internal corrections."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_trust_cause_consecutive_fit as old
import torch

reader, fit = old.reader, old.fit
LOCK = "943263059652dc4ebc237cae556594e24a9d792c74fc16dd40b41ddb1b78c16a"
PATH = reader.root / "rtm-autoresearch-1776-norm.npz"


def ranks(x):
    assert x.ndim == 1 and np.isfinite(x).all()
    _, idx, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[idx]


def lengths(x):
    a, b = x[..., 8:].reshape(*x.shape[:2], 2, 8).unbind(-2)
    return tuple(v.norm(dim=-1).numpy() for v in (a, b))


def describe(x):
    return {
        "zero": int((x == 0).sum()),
        "underThreshold": int((x < 0.05).sum()),
        "q10MedianQ90": np.quantile(x, [0.1, 0.5, 0.9]).tolist(),
    }


def stats(data, x, p):
    use = data[1].ravel() >= 1
    a, b = lengths(x)
    raw = data[3][:2].reshape(2, -1)
    assert p.shape == raw.shape
    np.testing.assert_allclose(p[:, ~use], raw[:, ~use], atol=1e-10, rtol=0)
    delta = abs(p - raw)
    out = {}
    for i, name in enumerate(("original", "flipped")):
        u, v = a[i, use], b[i, use]
        change = delta[i, use]
        out[name] = {
            "previous": describe(u),
            "current": describe(v),
            "absCorrectionQuantiles": np.quantile(change, [0.1, 0.5, 0.9]).tolist(),
            "spearman": float(np.corrcoef(ranks(u * v), ranks(change))[0, 1]),
        }
    return {"total": len(use), "eligible": int(use.sum()), "branches": out}


def prepare(path):
    assert reader.sha(old.PATH) == LOCK
    _, _, x, rows = old.inputs()
    with np.load(old.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == fit.ARMS
        w = torch.from_numpy(f["matrix"][fit.net.KINDS.index("internal")])
        saved = f["prob"][0].reshape(2, -1)
    model = fit.net.Reader(path)
    with torch.no_grad():

        def predict(v):
            z = torch.cat(
                [
                    fit.forecast(model, b, w, "internal")
                    for b in v.reshape(-1, 24).split(128)
                ]
            )
            return z[..., 1].sum(-1).reshape(2, -1).numpy()

        train = predict(x)
        replay = predict(rows)
    np.testing.assert_allclose(replay, saved, rtol=0, atol=1e-10)
    return {"source": np.array(LOCK), "train": train, "held": replay}


def report(key):
    assert reader.sha(PATH) == key and reader.sha(old.PATH) == LOCK
    train, held, x, rows = old.inputs()
    with (
        np.load(PATH, allow_pickle=False) as f,
        np.load(old.PATH, allow_pickle=False) as g,
    ):
        assert str(f["source"]) == LOCK
        error = float(abs(f["held"] - g["prob"][0].reshape(2, -1)).max())
        assert error <= 1e-10
        return {
            "run": 1776,
            "source": key,
            "previous": LOCK,
            "maxReplayError": error,
            "train": stats(train, x, f["train"]),
            "held": stats(held, rows, f["held"]),
        }


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--score":
        torch.set_num_threads(1)
        print(
            json.dumps(report(sys.argv[2]), sort_keys=True, indent=2, allow_nan=False)
        )
    else:
        torch.set_num_threads(4)
        fit.data.train.pairs.base.save(prepare(Path(sys.argv[1])), PATH)
