"""R2601–2604. Estimate separate trust weights for the forecast and the innovation."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_reply_fit as reply
import torch

base = reply.base
data = reply.data
train = reply.train
PATH = base.PATH.with_name("rtm-autoresearch-2604-separate.json")
PRIOR = "89cc4ee38658b275342a1163f2cd38479df33ec6855a7eacdc1e42dbb38f3c66"
HEADS = (*base.READ, "unprojected", "tied")


def pairs(lock, held):
    new, checks = reply.vectors(lock, held)
    sl = slice(128, None) if held else slice(0, 128)
    pairs = {}
    with np.load(data.PATH) as src, np.load(train.data.PATH) as f:
        x = f["test_x" if held else "x"]
        p = x[..., 1, 2, None]
        index = src["index"][sl]
        for name, values in zip(data.READ, src["scores"], strict=True):
            raw = np.tanh(values[index])
            m = raw[..., 0, :] + p * (raw[..., 1, :] - raw[..., 0, :])
            if name == "experienceOff":
                assert not raw.any()
                continue
            if name == "relationOff":
                assert not raw.any()
            pairs[name] = (m, new[name])
    m, i = pairs["internal"]
    np.testing.assert_allclose(m, new["expected"], rtol=0, atol=1e-14)
    pairs.update(tied=(m + i,), unprojected=(m, i), innovation=(i,), expected=(m,))
    return pairs, checks


def design(features, parts):
    return np.concatenate([base.interactions(features, v) for v in parts], axis=-1)


def solve(xw, inverse, zw, target, penalty, name):
    assert name in HEADS
    proj = (
        np.zeros((xw.shape[1], zw.shape[1])) if name == "unprojected" else inverse @ zw
    )
    u = zw - xw @ proj
    dot = float(abs(xw.T @ u).max())
    if name != "unprojected":
        assert dot < 1e-8
    lam = penalty * (2 if name == "tied" else 1)
    theta = base.ridge(u, target, lam)
    return proj, theta, dot, lam


def fit(batch, lock):
    _, source = reply.load(PRIOR)
    assert source == lock
    features, actual, d, resid = base.prepare(batch)
    parts, errors = pairs(lock, False)
    for k in base.READ:
        np.testing.assert_allclose(sum(parts[k]), actual[k], rtol=0, atol=1e-8)
    direct, _ = base.load(reply.direction.LOCK)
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
    for name in HEADS:
        z = design(features, parts[name])[sel]
        proj, theta, dot, lam = solve(
            xw, inverse, z * scale[:, None], target, penalty, name
        )
        _, folded, gap = base.correction(common, x, z, proj, theta)
        heads[name] = {
            "theta": theta.tolist(),
            "folded": folded.tolist(),
            "projection": proj.tolist(),
            "innerMax": dot,
            "foldError": gap,
            "penalty": lam,
        }
    return {
        "run": 2604,
        "reads": lock,
        "common": reply.direction.LOCK,
        "prior": PRIOR,
        "rank": rank,
        "penalty": penalty,
        "errors": errors,
        "models": heads,
    }


def load(lock):
    assert data.model.sha(PATH) == lock
    doc = json.loads(PATH.read_text())
    assert (
        doc["run"] == 2604
        and doc["common"] == reply.direction.LOCK
        and doc["prior"] == PRIOR
    )
    assert doc["penalty"] > 0 and max(doc["errors"]) < 1e-12
    heads = doc["models"]
    assert set(heads) == set(HEADS)
    for name, row in heads.items():
        width = 56 if name == "tied" else 112
        assert row["penalty"] == doc["penalty"] * (2 if name == "tied" else 1)
        for k, shape in [
            ("theta", (width,)),
            ("projection", (70, width)),
            ("folded", (70,)),
        ]:
            row[k] = np.array(row[k])
            assert row[k].shape == shape and np.isfinite(row[k]).all()
        np.testing.assert_allclose(
            row["folded"], -row["projection"] @ row["theta"], rtol=0, atol=1e-12
        )
        if name == "unprojected":
            assert not row["projection"].any()
        else:
            assert row["innerMax"] < 1e-8
    old, source = reply.load(PRIOR)
    assert doc["reads"] == source
    heads.update(innovation=old["internal"], expected=old["expected"])
    return heads, source


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = fit(train.paths(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
