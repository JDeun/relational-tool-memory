"""R2226. History bootstrap conditioned on fixed readers and direction labels."""

import json
import sys

import numpy as np
import rtm_carry_online_current_weakening as trial
import torch

SEED = 222601


def report(lock):
    assert trial.trial.model.sha(trial.PATH) == lock
    with np.load(trial.PATH) as f:
        source = str(f["source"])
        for k, v in trial.prepare(source).items():
            np.testing.assert_array_equal(f[k], v)
        linear, square, leave = f["linear"], f["square"], f["leave"]
        removed = f["removed"]
    assert linear.shape == square.shape == (6, 128)
    idx = np.random.default_rng(SEED).integers(128, size=(20000, 128))
    rows = {}
    for i, name in enumerate(trial.trial.NAMES):
        l = linear[i, idx].sum(1)
        a = square[i, idx].sum(1)
        result = trial.strength(l, a)
        assert np.array_equal(result > 0, l > 0)
        rows[name] = {
            "positive": float(np.mean(result > 0)),
            "quantiles": np.quantile(result, [0.025, 0.5, 0.975]).tolist(),
            "empty": int((a == 0).sum()),
            "minRemoved": int(removed[i]),
            "positiveLeave": int((leave[i] > 0).sum()),
            "leaveMax": float(leave[i].max()),
            "slope": float(linear[i].sum()),
            "curvature": float(square[i].sum()),
        }
    main = rows["alignedInternal"]
    return {
        "run": 2226,
        "source": lock,
        "training": source,
        "seed": SEED,
        "draws": len(idx),
        "rows": rows,
        "predictionMatched": 1 <= main["minRemoved"] <= 5 and main["positive"] < 0.25,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
