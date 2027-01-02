"""R2045. Read every prospective input with fixed old and drift-aware weights."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_collapse as collapse
import rtm_carry_delivery_surrogate_features as features
import torch

drift = features.drift
model = drift.model
sha = features.sha
PATH = features.PATH.with_name("rtm-autoresearch-2045-surrogate-frozen.npz")
TIMES = PATH.with_name("rtm-autoresearch-2045-times.json")
WEIGHTS = {
    drift.train.PATH: "3ee8c64c8c36ea4eaaf19aace9744b0a1e1fe9d30ea513977770ca66ef21b7b2",
    collapse.PATH: "8e048b42a39f8f895b1ee8529ff23c6690587264611fc3b82eb248b0358d6112",
    drift.PATH: "699b8a2a709ecc3a1a5ac1e3dd255a4747a354177de4af06b72c15aaedba95d1",
    drift.RIDGE: "7498879c58b527b7bb31979e3c3754561ef64adbaef3608ed77cc9394bf4b4a1",
}
NAMES = (*model.KINDS, "erased", "ridge", "previous", "tangent", "distilled", "keep")


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def verify_weights():
    for path, lock in WEIGHTS.items():
        assert sha(path) == lock
    for path in (drift.train.PATH, drift.PATH):
        with np.load(path, allow_pickle=False) as f:
            assert (
                tuple(f["names"]) == model.KINDS
                and str(f["prompt"]) == model.prompt.PROMPT
            )
            np.testing.assert_array_equal(f["ids"], model.prompt.IDS)
            assert (f["divisors"] > 0).all()


def unique(doc, orig, x, valid):
    # Share evaluations only within one history, request and identical delivery prefix.
    steps = doc["steps"]
    n = (steps[:, :, None] <= np.arange(64)).sum(1)
    i, j, t = np.where(valid.numpy())
    prefix = doc["paths"][i, j] % (1 << n[i, t])
    key = (64 * i + t) * 256 + prefix
    _, loc, inverse = np.unique(key, return_index=True, return_inverse=True)
    for u in (orig, x):
        rows = u[valid]
        assert torch.equal(rows[loc][inverse], rows)
    return loc, inverse


def validate(doc, raw):
    _, left, right = features.audit(doc)
    _, state, keep, valid = features.batch(doc)
    assert tuple(raw["names"]) == NAMES and tuple(raw["weights"]) == tuple(
        WEIGHTS.values()
    )
    assert raw["checks"].shape == (2, 6) and abs(raw["checks"]).max() < 1e-8
    np.testing.assert_array_equal(raw["ordinary"], [6, 0])
    s = torch.from_numpy(raw["scores"])
    assert (
        s.shape == (len(NAMES), 256, 17, 64)
        and s.isfinite().all()
        and not s[:, ~valid].any()
    )
    p = drift.direct.project(state, s, keep).numpy()
    np.testing.assert_array_equal(p, raw["forecast"])
    assert np.isfinite(p).all() and -1e-12 <= p.min() <= p.max() <= 1 + 1e-12
    for name in ("relationOff", "keep"):
        assert not s[NAMES.index(name)].any()
        np.testing.assert_array_equal(p[NAMES.index(name)], doc["keep"])
    idx = drift.study.first_index(doc["slot"])
    unchanged = idx == np.arange(64)
    np.testing.assert_allclose(
        p[0, unchanged], p[NAMES.index("erased"), unchanged], atol=1e-10, rtol=0
    )
    for k in ("scores", "forecast"):
        for a in raw[k]:
            features.reuse.discrepancy(a, left, right, 1e-10)
    return p


def prepare(path, lock):
    assert sha(features.PATH) == lock
    verify_weights()
    doc = read(features.PATH)
    features.audit(doc)
    batch = features.batch(doc)
    orig, state, keep, valid = batch
    x = drift.encode(batch, doc["slot"])[0]
    loc, inverse = unique(doc, orig, x, valid)
    previous = read(drift.train.PATH)
    current = read(drift.PATH)
    coef = torch.from_numpy(read(collapse.PATH)["coefficients"])
    w = read(drift.RIDGE)["weight"]
    old = orig[valid][loc]
    rows = x[valid][loc]
    print("unique", len(rows), "total", int(valid.sum()), flush=True)
    t = perf_counter()
    reader = model.prior.study.net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - t}
    scores = torch.zeros((len(NAMES), *valid.shape), dtype=keep.dtype)
    checks = []
    with torch.no_grad():
        for i, k in enumerate(NAMES[:-1]):
            t = perf_counter()
            if k == "ridge":
                result = torch.from_numpy(drift.direct.ridge.features(rows.numpy()) @ w)
            elif k in ("tangent", "distilled"):
                result = collapse.bilinear(old, coef[int(k == "distilled")])
            else:
                raw = previous if k == "previous" else current
                inputs = (
                    old
                    if k == "previous"
                    else drift.erase(rows)
                    if k == "erased"
                    else rows
                )
                kind = k if k in model.KINDS else "internal"
                weight = "internal" if kind == "relationOff" else kind
                params = torch.from_numpy(raw[weight + "_weights"])
                scale = float(raw["divisors"][model.KINDS.index(weight)])
                result = (
                    torch.cat(
                        [model.read(reader, u, kind, params) for u in inputs.split(256)]
                    )
                    / scale
                )
            times[k] = perf_counter() - t
            scores[i, valid] = result[inverse]
            print(k, times[k], flush=True)
            if k in ("previous", "internal"):
                probe = inputs[:: len(inputs) // 16][:16]
                checks.append(list(model.prior.audit(reader, probe, params).values()))
        pred = drift.direct.project(state, scores, keep)
        after = reader.base.net.ordinary()
    assert torch.equal(before, after) and before.shape == (6, 248320)
    out = {
        "source": np.array(lock),
        "weights": np.array(list(WEIGHTS.values())),
        "names": np.array(NAMES),
        "scores": scores.numpy(),
        "forecast": pred.numpy(),
        "checks": np.asarray(checks),
        "ordinary": np.array([len(after), 0]),
        "count": np.array([len(rows), int(valid.sum())]),
    }
    validate(doc, out)
    return out, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(model.base, "PROMPT", model.prompt.PROMPT),
        patch.object(model.base, "WORDS", model.prompt.WORDS),
        patch.object(model.base, "IDS", model.prompt.IDS),
    ):
        doc, times = prepare(Path(sys.argv[1]), sys.argv[2])
    features.fresh.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["checks"])
