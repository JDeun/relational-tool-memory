"""R2163. Include every previous comparator once, matching the relation-off policy."""

import json
import sys

import numpy as np
import rtm_carry_online_current_anchor_delayed as trial
import rtm_carry_online_current_conditional_score as prior
import torch


def report(lock):
    assert trial.model.sha(trial.PATH) == lock
    with np.load(trial.PATH) as f:
        source = str(f["source"])
        data = trial.decisions(source)
        assert tuple(f["names"]) == trial.NAMES
        for k, v in data.items():
            np.testing.assert_array_equal(f[k], v)
        errors = f["errors"]
        assert errors.shape == (216,) and errors.max() < 1e-9
        pred = f["forecast"]
    old = trial.old
    idx = old.NAMES.index("error")
    keep = [j for j in range(len(old.NAMES)) if j != idx]
    names = (
        *trial.NAMES,
        *(
            old.NAMES[j]
            if old.NAMES[j] in ("none", "fourth")
            else "prior_" + old.NAMES[j]
            for j in keep
        ),
    )
    with np.load(old.PATH) as f:
        for k in ("steps", "flips"):
            np.testing.assert_array_equal(data[k], f[k])
        for k in ("start", "choices"):
            np.testing.assert_array_equal(data[k][-1], f[k][idx])
            data[k] = np.concatenate([data[k], f[k][keep]])
        previous = f["forecast"]
        np.testing.assert_array_equal(pred[-1], previous[idx])
        pred = np.concatenate([pred, previous[keep]])
    assert pred.shape == (13, 384, 9, 64)
    result = prior.compare(2163, lock, source, names, data, pred, errors)
    result["reference"] = trial.REFERENCE
    result["sameAsError"] = "relationOff"
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
