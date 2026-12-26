"""R2577–2580. Learn corrections orthogonal to a direct trust model on training only."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_stability as stable
import torch

original = stable.original
train = stable.train
model = stable.model
centers = stable.fit.centers
PATH = stable.PATH.with_name("rtm-autoresearch-2580-residual.json")
RCOND = 1e-10
READ = centers.READ


def interactions(features, v):
    assert (
        features.shape[:-2] == v.shape[:-1]
        and features.shape[-1] == 14
        and v.shape[-1] == 4
    )
    return (features[..., None, :] * v[..., None, :, None]).reshape(
        *features.shape[:-1], 56
    )


def design(features, direct):
    return np.concatenate([features, interactions(features, direct)], axis=-1)


def projection(x):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    assert s[0] > 0
    keep = s > RCOND * s[0]
    return (vt[keep].T / s[keep]) @ u[:, keep].T, s, int(keep.sum())


def ridge(a, r, penalty):
    assert penalty > 0
    coef = np.linalg.solve(a.T @ a + penalty * np.eye(a.shape[1]), a.T @ r)
    np.testing.assert_allclose(
        a.T @ (r - a @ coef), penalty * coef, atol=1e-10, rtol=1e-10
    )
    return coef


def correction(common, x, z, p, theta):
    # The common prediction has already been clipped. Keep this nonlinearity.
    folded = -(p @ theta)
    a = np.clip(common + x @ folded + z @ theta, 0, 1)
    check = np.clip(common + (z - x @ p) @ theta, 0, 1)
    gap = float(abs(a - check).max())
    assert gap < 1e-10
    return a, folded, gap


def prepare(batch):
    b, full, y, when, wrong = batch
    columns, f, _ = train.features(b, full, when, np.arange(4), wrong)
    d = f - b
    features = original.prev.fit.features(columns, d, True)
    assert features.shape == (128, 9, 4, 64, 14)
    assert model.sha(centers.PATH) == stable.fit.study.prior.CENTER
    assert model.sha(train.data.PATH) == train.old.SOURCE
    with np.load(centers.PATH) as f0:
        assert tuple(f0["names"]) == READ and str(f0["source"]) == centers.folded.SOURCE
        vectors = dict(zip(READ, np.tanh(f0["scores"]), strict=True))
    return features, vectors, d, y - f


def fit(batch):
    features, vectors, d, residual = prepare(batch)
    weight = np.broadcast_to(train.W[None, :, None, None] / 4, d.shape)
    selected = d != 0
    root = np.sqrt(weight[selected])
    scale = d[selected] * root
    x = design(features, vectors["direct"])[selected]
    weighted = x * scale[:, None]
    penalty = 0.01 * float(scale @ scale)
    coef = ridge(weighted, root * residual[selected], penalty)
    alpha = np.clip(1 + x @ coef, 0, 1)
    err = root * residual[selected] + (1 - alpha) * scale
    inverse, s, rank = projection(weighted)
    heads = {}
    for name in (*READ, "unprojected"):
        raw = vectors["internal" if name == "unprojected" else name]
        z = interactions(features, raw)[selected]
        zw = scale[:, None] * z
        p = np.zeros((70, 56)) if name == "unprojected" else inverse @ zw
        u = zw - weighted @ p
        dot = float(abs(weighted.T @ u).max())
        if name != "unprojected":
            assert dot < 1e-8
        theta = ridge(u, err, penalty)
        rate, folded, gap = correction(alpha, x, z, p, theta)
        change = float(abs(rate - alpha).max())
        if name == "direct":
            assert change < 1e-10 and abs(u).max() < 1e-8
        heads[name] = {
            "projection": p.tolist(),
            "theta": theta.tolist(),
            "folded": folded.tolist(),
            "innerMax": dot,
            "foldError": gap,
            "maxChange": change,
            "massRatio": float(np.sum(u * u) / np.sum(zw * zw)),
        }
    return {
        "run": 2580,
        "input": train.old.SOURCE,
        "source": stable.fit.study.prior.CENTER,
        "rcond": RCOND,
        "penalty": penalty,
        "direct": coef.tolist(),
        "rank": rank,
        "rows": len(x),
        "singularValues": s.tolist(),
        "models": heads,
    }


def load(lock):
    assert model.sha(PATH) == lock
    doc = json.loads(PATH.read_text())
    assert (
        doc["run"] == 2580
        and doc["input"] == train.old.SOURCE
        and doc["source"] == stable.fit.study.prior.CENTER
    )
    assert doc["rcond"] == RCOND and doc["penalty"] > 0 and 0 < doc["rank"] <= 70
    coef = np.array(doc["direct"])
    assert coef.shape == (70,) and np.isfinite(coef).all()
    heads = doc["models"]
    assert set(heads) == {*READ, "unprojected"}
    for name, row in heads.items():
        for k, shape in (("projection", (70, 56)), ("theta", (56,)), ("folded", (70,))):
            row[k] = np.array(row[k])
            assert row[k].shape == shape and np.isfinite(row[k]).all()
        np.testing.assert_allclose(
            row["folded"], -row["projection"] @ row["theta"], atol=1e-12, rtol=0
        )
        assert row["foldError"] < 1e-10
        if name == "unprojected":
            assert not row["projection"].any()
        else:
            assert row["innerMax"] < 1e-8
    assert heads["direct"]["maxChange"] < 1e-10
    return coef, heads


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = fit(train.paths())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
