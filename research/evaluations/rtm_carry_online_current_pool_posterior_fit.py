"""R2619–2621. Fit a correction from evidence remaining after later observations."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_direction as direction
import rtm_carry_online_current_pool_posterior as post
import rtm_carry_online_current_pool_replies as data
import rtm_carry_online_current_pool_reply_fit as reply
import torch

base = direction.run.residual
train = base.train
PATH = base.PATH.with_name("rtm-autoresearch-2621-posterior.json")
READ = (*base.READ, "expected", "surprise", "unprojected")


READ_LOCK = "c5cbb80ea55f49998e4cab8ef654d547f3938c11608b56183e65eecaec5f4c79"


def interactions(x, v):
    assert x.shape[:-1] == v.shape[:-1] and x.shape[-1] == 14 and v.shape[-1] == 4
    return (x[..., None, :] * v[..., None]).reshape(*x.shape[:-1], 56)


def vectors(lock, held):
    assert data.model.sha(post.PATH) == lock
    old, _ = reply.vectors(READ_LOCK, held)
    sl = slice(128, None) if held else slice(0, 128)
    with (
        np.load(post.PATH) as p,
        np.load(data.PATH) as src,
        np.load(train.data.PATH) as f,
    ):
        assert str(p["source"]) == train.old.SOURCE and p["checks"].max() < 1e-11
        assert p["error"] < 1e-11 and p["prefixes"] > 0
        e = p["dev" if held else "train"]
        index = src["index"][sl]
        x = f["test_x" if held else "x"]
        r = np.broadcast_to(x[..., 1, 3, None], e.shape)
        result = {}
        checks = []
        for k, v in zip(data.READ, src["scores"], strict=True):
            two = np.broadcast_to(np.tanh(v[index])[..., None, :, :], (*e.shape, 2, 4))
            result[k], m, error = reply.split(two, e, r)
            checks.append(error)
            if k == "internal":
                result["expected"] = m
        assert not result["relationOff"].any() and not result.pop("experienceOff").any()
        result["surprise"] = np.zeros_like(result["internal"])
        result["surprise"][..., 0] = r - e
        result["unprojected"] = result["internal"]
        assert set(result) == set(old)
    return result, np.max(checks, axis=0).tolist()


def fit(batch, lock):
    features, actual, d, resid = base.prepare(batch)
    v, errors = vectors(lock, False)
    np.testing.assert_allclose(
        v["expected"] + v["internal"],
        np.broadcast_to(actual["internal"][..., None, :], v["internal"].shape),
        atol=1e-8,
        rtol=0,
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
        z = interactions(features[sel], v[name][sel])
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
        "run": 2621,
        "posterior": lock,
        "reads": READ_LOCK,
        "common": direction.LOCK,
        "rank": rank,
        "penalty": penalty,
        "errors": errors,
        "models": heads,
    }


def load(lock):
    assert data.model.sha(PATH) == lock
    doc = json.loads(PATH.read_text())
    assert doc["run"] == 2621 and doc["common"] == direction.LOCK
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
    assert doc["reads"] == READ_LOCK
    return heads, doc["posterior"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = fit(train.paths(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
