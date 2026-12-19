"""R3681-3686. A deviation-only second write with a neutral reference."""

import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_component as base
import torch

ROOT = base.factor.ROOT
PATH = ROOT / "rtm-autoresearch-3681-deviation-input.npz"
SEEDS = base.SEEDS
predict = base.fit.base.predict


def output(seed):
    return ROOT / f"rtm-autoresearch-{3682 + SEEDS.index(seed)}-deviation.npz"


def transform(x, mu, scale):
    assert x.shape[-2:] == (2, 8) and (x[..., 1, 0] == 1).all()
    out = x.copy()
    out[..., 1, :] = (x[..., 1, :] - mu) / scale
    np.testing.assert_array_equal(out[..., 0, :], x[..., 0, :])
    np.testing.assert_allclose(
        out[..., 1, :] * scale + mu, x[..., 1, :], rtol=0, atol=1e-14
    )
    assert not out[..., 1, 0].any() and np.isfinite(out).all()
    return out


def material():
    (x, keep, b, a), locks = base.training()
    z = x.numpy()[keep.numpy()].reshape(-1, 2, 8)[:, 1]
    assert z.shape == (32742, 8)
    mu = z.mean(0)
    scale = z.std(0).clip(min=0.05)
    new = transform(x.numpy(), mu, scale)
    np.testing.assert_allclose(
        new[keep.numpy()].reshape(-1, 2, 8)[:, 1].mean(0), 0, rtol=0, atol=1e-12
    )
    data = base.inputs()
    with np.load(base.PATH) as prev:
        assert set(data) == set(prev.files)
        for k, v in data.items():
            np.testing.assert_array_equal(v, prev[k])
    data["x"] = transform(data["x"].reshape(-1, 2, 8), mu, scale).reshape(-1, 16)
    assert len(np.unique(data["x"], axis=0)) == len(data["x"])
    data["mu"] = mu
    data["scale"] = scale
    data["original"] = np.array(base.model.sha(base.PATH))
    data["quadratic"] = np.stack([v.numpy().reshape(5, -1).sum(1) for v in (b, a)])
    return ((torch.from_numpy(new), keep, b, a), locks), data


def checked(reader, doc, x, times):
    predict(reader, doc, x, times)
    ref = x[:: len(x) // 16].clone()
    ref[:, 1] = 0
    for k in ("internal", "direct", "mixed"):
        init = base.model.policy.policy.initial(k).numpy()
        np.testing.assert_array_equal(doc["w_" + k][1, 0], init[1, 0])
        w = torch.from_numpy(doc["w_" + k])
        signal = base.model.read(reader, ref, w, k)
        assert signal.abs().max() < 1e-9
    doc["neutral"] = base.model.audit(reader, ref, torch.from_numpy(doc["w_internal"]))


@contextmanager
def centered():
    train, features = material()
    # Keep all R3608 order, optimization and score checks; redirect only this process.
    with (
        patch.object(base, "training", return_value=train),
        patch.object(base, "inputs", return_value=features),
        patch.object(base, "output", output),
        patch.object(base, "PATH", PATH),
        patch.object(base.fit.base, "predict", checked),
    ):
        yield


if __name__ == "__main__":
    torch.set_num_threads(4)
    with centered():
        base.run(Path(sys.argv[1]), sys.argv[2:] == ["--check"])
