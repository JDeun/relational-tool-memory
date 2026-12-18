"""R2525–2528. Estimate trust by partial pooling, then learn within-cell adjustments."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_range as study
import torch

gate = study.gate
train = study.train
centers = gate.centers
PATH = train.PATH.with_name("rtm-autoresearch-2528-pooling.json")
LEAVES = study.SIZES["disagree"]


def groups(b, f, wrong, stop, active, training):
    assert centers.model.sha(centers.Z) == centers.Z_HASH
    with np.load(centers.Z) as src:
        data = src["x" if training else "test_x"][..., 1, :]
    if training:
        data = np.broadcast_to(data[:, :, None], (*b.shape, 8))
    return study.partitions(
        data[..., 1], data[..., 3], data[..., 4], wrong, stop, active, b, f
    )


def pool(keys, d, error, weight, penalty):
    assert penalty > 0
    baseline = np.ones(1)
    stages = {}
    for name, n in study.SIZES.items():
        if n > LEAVES:
            break
        prior = np.repeat(baseline, n // len(baseline))
        k = keys[name].ravel()
        u = np.bincount(k, weights=(weight * d * error).ravel(), minlength=n)
        m = np.bincount(k, weights=(weight * d**2).ravel(), minlength=n)
        baseline = np.clip((u + penalty * prior) / (m + penalty), 0.0, 1.0)
        np.testing.assert_allclose(baseline[m == 0], prior[m == 0], rtol=0, atol=1e-13)
        stages[name] = {"alpha": baseline.tolist(), "mass": m.tolist()}
    return baseline, stages


def fit_cell(x, w, d, r, penalty):
    mass = w * d * d
    if not mass.sum():
        return np.zeros(x.shape[1]), np.zeros(x.shape[1]), 0.0
    center = np.average(x, axis=0, weights=mass)
    z = x - center
    u = z * d[:, None]
    gram = u.T @ (w[:, None] * u) + penalty * np.eye(x.shape[1])
    theta = np.linalg.solve(gram, u.T @ (w * r))
    err = abs(mass @ (z @ theta))
    assert err < 1e-11
    np.testing.assert_allclose(
        u.T @ (w * (r - u @ theta)), penalty * theta, atol=1e-11, rtol=0
    )
    return center, theta, float(err)


def fit(batch):
    b, full, y, when, wrong = batch
    b = np.broadcast_to(b, full.shape)
    active = np.broadcast_to(np.arange(64) >= when[..., None] + 2, b.shape)
    f = np.where(active, full, b)
    stop = np.broadcast_to(np.arange(4), wrong.shape)
    keys = groups(b, f, wrong.astype(int), stop, active, True)
    d = f - b
    w = np.broadcast_to(train.W[None, :, None, None] / 4, b.shape)
    penalty = float(np.sum(w * d * d) / 128)
    baseline, stages = pool(keys, d, y - b, w, 8 * penalty)
    key = keys["disagree"]
    residual = y - b - d * baseline[key]
    assert centers.model.sha(centers.PATH) == study.prior.CENTER
    with np.load(centers.PATH) as src, np.load(train.data.PATH) as inputs:
        assert tuple(src["names"]) == centers.READ
        vectors = dict(zip(centers.READ, np.tanh(src["scores"]), strict=True))
        vectors["raw"] = inputs["x"].reshape(128, 9, 4, 16)
    selectors = [np.where((key == i) & (d != 0)) for i in range(LEAVES)]
    stored = {}
    for name, features in vectors.items():
        entries = [
            fit_cell(features[idx[:3]], w[idx], d[idx], residual[idx], penalty)
            for idx in selectors
        ]
        means, coef, errors = zip(*entries, strict=True)
        stored[name] = {
            "centers": np.stack(means).tolist(),
            "coef": np.stack(coef).tolist(),
            "maxError": max(errors),
        }
    return {
        "run": 2528,
        "source": study.prior.CENTER,
        "input": train.old.SOURCE,
        "trace": centers.Z_HASH,
        "penalty": penalty,
        "stages": stages,
        "models": stored,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = fit(train.paths())
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
