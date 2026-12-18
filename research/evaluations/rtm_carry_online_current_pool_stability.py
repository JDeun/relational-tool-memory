"""R2555–2557. Refit the last trust adjustments after omitting groups of histories."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_pooling_score as original
import torch

fit = original.fit
train = fit.train
model = fit.centers.model
LOCK = "9f0018254b13663c2e415442c90cab2f70c6f167be7f090a5fe71a191b59d730"
REFERENCE = "7e065f4839919a1940f6e85434e87b1d25cc4380a218c891698129462f180323"
PATH = fit.PATH.with_name("rtm-autoresearch-2557-stability.json")
SEED = 255501


def exclusions():
    ids = np.random.default_rng(SEED).permutation(128).reshape(8, 16)
    np.testing.assert_array_equal(np.sort(ids.ravel()), np.arange(128))
    return ids


def selectors(key, delta, exclude):
    allowed = np.ones(key.shape[0], bool)
    allowed[exclude] = False
    rows = allowed[:, None, None, None] & (delta != 0)
    parts = [np.where(rows & (key == i)) for i in range(fit.LEAVES)]
    assert sum(len(idx[0]) for idx in parts) == rows.sum()
    assert not np.isin(np.concatenate([idx[0] for idx in parts]), exclude).any()
    return parts


def refit(batch):
    baseline, models = original.material(LOCK)
    doc = json.loads(fit.PATH.read_text())
    assert fit.fit(batch) == doc
    b, full, y, when, wrong = batch
    b = np.broadcast_to(b, full.shape)
    active = np.broadcast_to(np.arange(64) >= when[..., None] + 2, b.shape)
    f = np.where(active, full, b)
    stop = np.broadcast_to(np.arange(4), wrong.shape)
    key = fit.groups(b, f, wrong.astype(int), stop, active, True)["disagree"]
    d = f - b
    w = np.broadcast_to(train.W[None, :, None, None] / 4, b.shape)
    residual = y - b - d * baseline[key]
    penalty = doc["penalty"] * 112 / 128
    with np.load(fit.centers.PATH) as src, np.load(train.data.PATH) as inputs:
        vectors = dict(zip(fit.centers.READ, np.tanh(src["scores"]), strict=True))
        vectors["raw"] = inputs["x"].reshape(128, 9, 4, 16)
    assert set(vectors) == set(models)
    stored = {k: [] for k in models}
    splits = exclusions()
    for exclude in splits:
        parts = selectors(key, d, exclude)
        for k, u in vectors.items():
            cells = [
                fit.fit_cell(u[idx[:3]], w[idx], d[idx], residual[idx], penalty)
                for idx in parts
            ]
            centers, coef, errors = zip(*cells, strict=True)
            stored[k].append(
                {
                    "centers": np.stack(centers).tolist(),
                    "coef": np.stack(coef).tolist(),
                    "maxError": max(errors),
                }
            )
    return {
        "run": 2557,
        "seed": SEED,
        "base": LOCK,
        "exclusions": splits.tolist(),
        "penalty": penalty,
        "models": stored,
    }


def load(lock):
    baseline, full = original.material(LOCK)
    assert model.sha(PATH) == lock
    doc = json.loads(PATH.read_text())
    assert doc["base"] == LOCK and doc["seed"] == SEED and doc["run"] == 2557
    assert doc["penalty"] == json.loads(fit.PATH.read_text())["penalty"] * 112 / 128
    np.testing.assert_array_equal(doc["exclusions"], exclusions())
    models = doc["models"]
    assert set(full) == set(models)
    for k, rows in models.items():
        assert len(rows) == 8
        for row in rows:
            assert row["maxError"] < 1e-11
            for field in ("coef", "centers"):
                a = np.array(row[field])
                assert a.shape == (80, 16 if k == "raw" else 4) and np.isfinite(a).all()
                row[field] = a
    return baseline, full, models


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = refit(train.paths())
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
