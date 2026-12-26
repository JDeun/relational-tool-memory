"""R3945. Export only verified centered writes and unique, unlabelled read inputs."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_centered_correction as training
import torch

ROOT = training.cross.ROOT
PATH = ROOT / "rtm-autoresearch-3945-centered-input.npz"
sha = training.dual.model.sha


def build():
    batch, locks, features = training.prepare()
    x = features["x"].reshape(-1, 2, 8)
    assert x.shape == (6971, 2, 8) and np.isfinite(x).all()
    assert len(np.unique(x.reshape(-1, 16), axis=0)) == len(x)
    weights = []
    hashes = []
    with np.load(training.dual.fit.base.rank.PATH) as f:
        h = f["h"] / f["scale"]
    for seed in training.dual.train.SEEDS:
        source = training.output(seed)
        with np.load(source) as z:
            assert int(z["seed"]) == seed and tuple(z["training"]) == tuple(locks)
            assert str(z["input"]) == sha(training.dual.train.PATH)
            np.testing.assert_array_equal(
                z["batch"], training.dual.base.batch_key(batch)
            )
            np.testing.assert_array_equal(
                z["order"].ravel(), np.random.default_rng(seed).permutation(2560)
            )
            assert z["audit"].max() < 1e-8 and z["ordinary"].tolist() == [6, 0]
            training.dual.verify(z, features["x"], h)
            weights.append(z["w_internal"])
        hashes.append(sha(source))
    w = np.stack(weights)
    assert w.shape == (5, 2, 8, 8) and np.isfinite(w).all()
    return {"x": x, "w": w, "weights": np.array(hashes)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else PATH
    assert not dest.exists()
    training.dual.model.save(dest, build())
    print(sha(dest))
