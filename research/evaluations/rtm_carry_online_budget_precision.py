"""R3252. Sensitivity to the numerical reference of each frozen backbone."""

import json

import numpy as np
import rtm_carry_online_budget_backbones as trial
import torch

REFERENCE = (3079, 3080, 3081)


def check():
    result = {}
    with np.load(trial.port.EXPORT) as f:
        x, w = f["x"], f["w"]
    for name, z, path in trial.load():
        if name == "0.8B":
            continue
        n = REFERENCE[trial.MODELS.index(name) - 1]
        (previous,) = trial.ROOT.glob(f"rtm-autoresearch-{n}-response-*.npz")
        with np.load(previous) as ref, np.load(path) as current:
            assert str(ref["revision"]) == str(current["revision"])
            scale = float(current["scale"]) / float(ref["scale"])
            diff = float(np.max(abs(current["mixed"] - ref["mixed"])))
            old = w[0] @ ref["mixed"][3] @ w[1].T / ref["scale"]
            alt = z.copy()
            alt[trial.a.TARGET] *= scale
            alt[trial.a.NAMES.index("linearized")] = np.einsum(
                "...i,ij,...j->...", x[..., 0, :], old, x[..., 1, :]
            )
        changes = np.zeros(len(z), int)
        total = 0
        for t in range(2):
            for start in range(0, 256, 32):
                sl = slice(start, start + 32)
                a, _ = trial.bounded.decisions(z[:, t, sl])
                b, _ = trial.bounded.decisions(alt[:, t, sl])
                changes += (a != b).sum((1, 2, 3))
                total += a[0].size
        result[name] = {
            "before": trial.sha(previous),
            "now": trial.sha(path),
            "relativeScaleChange": scale - 1,
            "maxDerivativeDifference": diff,
            "pathPairs": total,
            "changes": dict(zip(trial.a.NAMES, changes.tolist(), strict=True)),
        }
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(check(), sort_keys=True, indent=2, allow_nan=False))
