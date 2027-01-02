"""R903. Build adjacent, prefix-only relationship states with separate training supervision."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_horizon as horizon
import torch

trial, b, ROOT = horizon.trial, horizon.b, horizon.trial.ROOT


def adjacent(x):
    assert x.shape[-1] == 16 and x.shape[-2] in (8, 64)
    current = x[..., 8:]
    np.testing.assert_allclose(current.sum(-1), 0.5, rtol=0, atol=1e-12)
    previous = np.concatenate([current[..., :1, :], current[..., :-1, :]], axis=-2)
    return np.concatenate([previous, current], axis=-1)


def prepare():
    old = horizon.prepare()
    assert old == b.fresh.read(ROOT / "rtm-autoresearch-894-inputs.json.gz")
    raw = b.fresh.read(ROOT / "rtm-autoresearch-868-inputs.json.gz")["sets"][:4]
    data = b.fresh.read(ROOT / "rtm-autoresearch-877-inputs.json.gz")["sets"][:4]
    x = np.array([r["x"] for r in old["sets"]])
    paired = adjacent(x)
    t = 2 * np.array([r["x"] for r in raw])[..., [10, 11, 14, 15]].sum(-1)
    flags = t[..., 0] > 0.5
    assert flags.sum() == 64
    np.testing.assert_allclose(
        t, np.broadcast_to(flags[..., None], t.shape), rtol=0, atol=1e-12
    )
    y = np.asarray([r["y"] for r in data])
    assert y.shape == (4, 32, 8) and np.isin(y, (0, 1)).all()
    _, off, on, _ = trial.choice.decode(paired[:4])
    _, off0, on0, _ = trial.choice.decode(x[:4])
    np.testing.assert_array_equal(off, off0)
    np.testing.assert_array_equal(on, on0)
    verified = np.where(flags[..., None], on, off)
    np.testing.assert_allclose(
        horizon.targets(x[:4].reshape(128, 8, 16), flags.ravel(), y.reshape(128, 8)),
        np.asarray([r["y"] for r in old["sets"][:4]]).reshape(128, 8),
        rtol=0,
        atol=1e-12,
    )
    rows = [
        {"x": z.tolist(), "version": r["version"]}
        for r, z in zip(old["sets"], paired, strict=True)
    ]
    for i in range(4):
        rows[i].update(
            y=y[i].tolist(), verified=verified[i].tolist(), excluded=off[i].tolist()
        )
    assert all(set(d) == {"x", "version"} for d in rows[4:])
    return {"sets": rows, "bridges": old["bridges"], "run": 903}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    src = prepare()
    b.fresh.write(args.output, src)
    print(trial.digest(src))
