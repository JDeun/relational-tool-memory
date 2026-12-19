"""R3985-3989. Standardize the request using only live training rows."""

import hashlib
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_centered_correction as prior
import torch

dual = prior.dual
LOCK = prior.LOCK
predict = dual.predict


def output(seed):
    return (
        prior.cross.ROOT
        / f"rtm-autoresearch-{3985 + dual.train.SEEDS.index(seed)}-both-writes.npz"
    )


def normalize(values, mu, scale):
    z = values.copy()
    z[..., 0, :] = (values[..., 0, :] - mu) / scale
    assert np.isfinite(z).all() and not z[..., 0, 0].any() and not z[..., 1, 0].any()
    np.testing.assert_array_equal(z[..., 1, :], values[..., 1, :])
    np.testing.assert_allclose(
        z[..., 0, :] * scale + mu, values[..., 0, :], rtol=0, atol=1e-14
    )
    return z


def prepare():
    (x, keep, b, c), locks, features = prior.prepare()
    raw = x.numpy().reshape(*keep.shape, 9, 2, 8)
    live = raw[keep.numpy()].reshape(-1, 2, 8)
    assert live.shape == (32742, 2, 8) and (live[:, 0, 0] == 1).all()
    mu = live[:, 0].mean(0)
    scale = live[:, 0].std(0).clip(min=0.05)
    fixed = normalize(raw, mu, scale)
    np.testing.assert_allclose(
        fixed[keep.numpy()].reshape(-1, 2, 8).mean(0), 0, atol=1e-12, rtol=0
    )
    values = normalize(features["x"].reshape(-1, 2, 8), mu, scale).reshape(-1, 16)
    assert len(values) == 6971
    digest = hashlib.sha256(
        np.concatenate([mu, scale, values.ravel()]).astype("<f8").tobytes()
    ).hexdigest()
    doc = dict(features, x=values, requestMean=mu, requestScale=scale)
    return (torch.from_numpy(fixed.reshape(x.shape)), keep, b, c), [*locks, digest], doc


@torch.no_grad()
def checked(reader, x, doc, timing):
    predict(reader, x, doc, timing)
    rows = x[:: len(x) // 16]
    errors = []
    for side in (0, 1):
        neutral = rows.clone()
        neutral[:, side] = 0
        for kind in ("internal", "direct", "mixed"):
            w = torch.from_numpy(doc["w_" + kind])
            np.testing.assert_array_equal(
                w.numpy()[:, 0], dual.initial(kind).numpy()[:, 0]
            )
            errors.append(dual.read(reader, neutral, w, kind).abs().max().item())
    assert max(errors) < 1e-9
    doc["neutral"] = np.array(errors)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(dual, "prepare", prepare),
        patch.object(dual, "loss", prior.original.loss),
        patch.object(dual, "output", output),
        patch.object(dual, "predict", checked),
    ):
        dual.run(sys.argv[1])
