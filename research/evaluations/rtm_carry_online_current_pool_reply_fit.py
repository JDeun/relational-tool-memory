"""R2596–2598. Learn a trust adjustment from the new information in an observed reply."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_direction as direction
import rtm_carry_online_current_pool_replies as data
import torch

base = direction.run.residual
train = base.train
PATH = base.PATH.with_name("rtm-autoresearch-2598-replies.json")
READ = (*base.READ, "expected", "surprise", "unprojected")


def split(v, e, r):
    assert v.shape == (*e.shape, 2, 4) and r.shape == e.shape
    assert 0 <= e.min() <= e.max() <= 1 and np.isin(r, [0, 1]).all()
    p = e[..., None]
    v0, v1 = v[..., 0, :], v[..., 1, :]
    m = (1 - p) * v0 + p * v1
    delta = v1 - v0
    new = (r[..., None] - p) * delta
    errors = np.array(
        [
            abs((1 - p) * (v0 - m) + p * (v1 - m)).max(),
            abs(m + new - np.where(r[..., None], v1, v0)).max(),
        ]
    )
    assert errors.max() < 1e-12
    return new, m, errors


def vectors(lock, held):
    assert data.model.sha(data.PATH) == lock
    sl = slice(128, None) if held else slice(0, 128)
    with np.load(data.PATH) as src, np.load(train.data.PATH) as f:
        assert str(src["source"]) == data.folded.SOURCE
        assert (
            tuple(src["names"]) == data.READ and str(src["input"]) == train.old.SOURCE
        )
        assert data.model.sha(train.data.PATH) == train.old.SOURCE
        assert src["checks"].max() < 1e-8 and src["error"] < 1e-8
        assert src["actualErrors"].max() < 1e-8 and (src["seconds"] > 0).all()
        np.testing.assert_array_equal(src["ordinary"], [6, 0])
        x = f["test_x" if held else "x"]
        index = src["index"][sl]
        np.testing.assert_array_equal(src["rows"][index], data.cases(x))
        e = x[..., 1, 2]
        r = x[..., 1, 3]
        result = {}
        checks = []
        for k, v in zip(data.READ, src["scores"], strict=True):
            result[k], m, error = split(np.tanh(v[index]), e, r)
            checks.append(error)
            if k == "internal":
                result["expected"] = m
        assert not result["relationOff"].any() and not result.pop("experienceOff").any()
        result["surprise"] = np.zeros_like(result["internal"])
        result["surprise"][..., 0] = r - e
        result["unprojected"] = result["internal"]
    assert set(result) == {*READ, "relationOff"}
    return result, np.max(checks, axis=0).tolist()


def fit(batch, lock):
    features, actual, d, resid = base.prepare(batch)
    v, errors = vectors(lock, False)
    np.testing.assert_allclose(
        v["expected"] + v["internal"], actual["internal"], atol=1e-8, rtol=0
    )
    direct, _ = base.load(direction.LOCK)
    sel = d != 0
    w = np.broadcast_to(train.W[None, :, None, None] / 4, d.shape)
    root = np.sqrt(w[sel])
    scale = root * d[sel]
    x = base.design(features, actual["direct"])[sel]
    xw = x * scale[:, None]
    penalty = 0.01 * float(scale @ scale)
    np.testing.assert_allclose(
        base.ridge(xw, root * resid[sel], penalty), direct, atol=1e-12, rtol=0
    )
    common = np.clip(1 + x @ direct, 0, 1)
    target = root * resid[sel] + (1 - common) * scale
    inverse, _, rank = base.projection(xw)
    heads = {}
    for name in READ:
        z = base.interactions(features, v[name])[sel]
        zw = z * scale[:, None]
        p = np.zeros((70, 56)) if name == "unprojected" else inverse @ zw
        u = zw - xw @ p
        dot = float(abs(xw.T @ u).max())
        if name != "unprojected":
            assert dot < 1e-8
        theta = base.ridge(u, target, penalty)
        _, folded, gap = base.correction(common, x, z, p, theta)
        heads[name] = {
            "theta": theta.tolist(),
            "folded": folded.tolist(),
            "projection": p.tolist(),
            "innerMax": dot,
            "foldError": gap,
            "mass": float(np.sum(u * u)),
        }
    return {
        "run": 2598,
        "reads": lock,
        "common": direction.LOCK,
        "rank": rank,
        "penalty": penalty,
        "errors": errors,
        "models": heads,
    }


def load(lock):
    assert data.model.sha(PATH) == lock
    doc = json.loads(PATH.read_text())
    assert doc["run"] == 2598 and doc["common"] == direction.LOCK
    assert doc["penalty"] > 0 and max(doc["errors"]) < 1e-12
    heads = doc["models"]
    assert set(heads) == set(READ)
    for k, row in heads.items():
        for field, shape in [
            ("theta", (56,)),
            ("projection", (70, 56)),
            ("folded", (70,)),
        ]:
            row[field] = np.array(row[field])
            assert row[field].shape == shape and np.isfinite(row[field]).all()
        np.testing.assert_allclose(
            row["folded"], -row["projection"] @ row["theta"], rtol=0, atol=1e-12
        )
        if k == "unprojected":
            assert not row["projection"].any()
        else:
            assert row["innerMax"] < 1e-8
    return heads, doc["reads"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = fit(train.paths(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
