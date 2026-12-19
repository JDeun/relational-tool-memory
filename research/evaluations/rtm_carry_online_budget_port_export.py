"""R3525. Deduplicate the exact paired writes. Keep all placement indices local."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_rewrite as experiment
import torch

PATH = experiment.PATH.with_name("rtm-autoresearch-3525-port-input.npz")


def build(groups):
    pairs = {
        (key, arm): inputs[arm]
        for key, (inputs, _, _) in groups.items()
        for arm in experiment.ARMS
    }
    unique, index = np.unique(
        np.concatenate(list(pairs.values())), axis=0, return_inverse=True
    )
    ids = np.split(index.ravel(), np.cumsum([len(v) for v in pairs.values()])[:-1])
    placement = dict(zip(pairs, ids, strict=True))
    for pair, x in pairs.items():
        np.testing.assert_array_equal(unique[placement[pair]], x)
    weights = []
    hashes = []
    for path in experiment.frozen.weights():
        with np.load(path) as f:
            weights.append(f["w_internal"])
        hashes.append(experiment.model.sha(path))
    w = np.stack(weights)
    assert (
        w.shape == (5, 2, 8, 8) and np.isfinite(w).all() and np.isfinite(unique).all()
    )
    return {
        "x": unique.reshape(-1, 2, 8),
        "w": w,
        "weights": np.array(hashes),
    }, placement


if __name__ == "__main__":
    torch.set_num_threads(1)
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else PATH
    assert not target.exists()
    data, index = build(experiment.build())
    experiment.model.save(target, data)
    print(sum(map(len, index.values())), len(data["x"]), experiment.model.sha(target))
