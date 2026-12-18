"""R2631–2633. Train two mixture weights while preserving every verified value."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_propagate as data
import torch

base = data.hull.prev.fit.base
train = base.train
PATH = train.PATH.with_name("rtm-autoresearch-2633-propagate.json")
NAMES = (*base.READ, "constant", "features")


def simplex(v):
    assert v.shape[-1] == 2 and np.isfinite(v).all()
    pos = np.maximum(v, 0)
    first = np.clip(0.5 * (1 + v[..., 0] - v[..., 1]), 0, 1)
    edge = np.stack([first, 1 - first], -1)
    q = np.where((pos.sum(-1) > 1)[..., None], edge, pos)
    w = np.concatenate([q, (1 - q.sum(-1))[..., None]], -1)
    assert w.min() >= 0 and w.max() <= 1
    return w


def design(x, values, k):
    if k == "constant":
        assert (x[..., 0] == 1).all()
        return x[..., :1]
    if k == "features":
        return x
    return base.design(x, values[k])


def branches(lock, held):
    assert data.model.sha(data.PATH) == lock
    with np.load(data.PATH) as f:
        assert str(f["source"]) == train.old.SOURCE and f["checks"].max() < 1e-11
        assert f["prefixes"] > 0 and f["error"] < 1e-11
        return f["dev" if held else "train"]


def fit(batch, lock):
    x, values, d, resid = base.prepare(batch)
    f = batch[0] + d
    q = branches(lock, False)
    np.testing.assert_allclose(q[..., 2], f, rtol=0, atol=1e-11)
    diff = q[..., :2] - f[..., None]
    sel = np.any(diff != 0, axis=-1)
    weight = np.broadcast_to(train.W[None, :, None, None] / 4, d.shape)[sel]
    root = np.sqrt(weight)
    scale = diff[sel] * root[:, None]
    penalty = 0.01 * float((scale**2).sum())
    heads = {}
    for k in NAMES:
        z = design(x, values, k)[sel]
        a = np.concatenate([scale[:, i, None] * z for i in range(2)], axis=1)
        theta = base.ridge(a, root * resid[sel], penalty).reshape(2, -1)
        v = z @ theta.T
        np.testing.assert_allclose(
            (v * scale).sum(-1), a @ theta.ravel(), atol=1e-11, rtol=0
        )
        heads[k] = theta.tolist()
    return {
        "run": 2633,
        "source": lock,
        "read": base.stable.fit.study.prior.CENTER,
        "penalty": penalty,
        "count": int(sel.sum()),
        "theta": heads,
    }


def load(lock):
    assert data.model.sha(PATH) == lock
    doc = json.loads(PATH.read_text())
    assert (
        doc["run"] == 2633
        and doc["penalty"] > 0
        and doc["read"] == base.stable.fit.study.prior.CENTER
    )
    heads = {}
    for k, v in doc["theta"].items():
        a = np.array(v)
        assert (
            a.shape == (2, {"constant": 1, "features": 14}.get(k, 70))
            and np.isfinite(a).all()
        )
        heads[k] = a
    assert set(heads) == set(NAMES)
    return heads, doc["source"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = fit(train.paths(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
