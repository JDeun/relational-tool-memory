"""R2129. Check identical observation prefixes across error paths."""

import json
import sys

import numpy as np
import rtm_carry_online_current_score as previous
import torch

trial = previous.trial
model = trial.model


def audit(arr, steps, flips):
    n, paths, length = arr.shape[:3]
    assert paths == 9 and length == 64 and steps.shape == (n, 8)
    bits = (steps[:, :, None] <= np.arange(length)).sum(1)
    prefix = flips[:, :, None] & ((1 << bits[:, None, :]) - 1)
    by_time = arr.reshape(n, paths, length, -1)
    comparisons = 0
    err = 0.0
    for j in range(1, paths):
        same = prefix[:, :j] == prefix[:, j : j + 1]
        match = same.any(1)
        first = same.argmax(1)
        ref = by_time[np.arange(n)[:, None], first, np.arange(length)]
        if match.any():
            err = max(err, float(np.max(np.abs(ref - by_time[:, j])[match])))
            comparisons += int(match.sum())
    return comparisons, err


def report(lock):
    assert model.sha(trial.PATH) == lock
    train, held = trial.load()
    results = {}
    with np.load(model.inputs.PATH) as f:
        for key, data in zip(("", "test_"), (train, held), strict=True):
            steps, flips = f[key + "steps"], f[key + "flips"]
            x, m, h, p, _ = data
            arrays = {"x": x.numpy(), "stats": np.stack([m, h, p], axis=-1)}
            if key:
                with np.load(trial.PATH) as doc:
                    for k in ("scores", "forecast"):
                        arrays[k] = np.moveaxis(doc[k], 0, -1)
            rows = {}
            for k, a in arrays.items():
                count, err = audit(a, steps, flips)
                assert count > 0 and np.isfinite(a).all() and err < 1e-10
                rows[k] = {"comparisons": count, "maxError": err}
            results[key or "train"] = rows
    return {"run": 2129, "source": lock, "results": results}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
