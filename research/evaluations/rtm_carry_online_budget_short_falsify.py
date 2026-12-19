"""R4531. Falsification checks for the late read on the R3456 fixture only."""

import json

import numpy as np
import rtm_carry_online_budget_short_forecasts as forecast
import torch


def audit():
    doc = forecast.replay()
    original = forecast.digest(doc["indices"])
    hold = dict(doc, indices=doc["indices"].copy())
    hold["indices"][1] = hold["indices"][0]
    steps = doc["steps"]
    u, v = steps[:, 5] + 2, steps[:, 6]
    time = np.arange(64)
    post = (v > u)[:, None] & (time >= v[:, None])
    assert post.any() and (~post).any()
    flips = doc["flips"]
    prefix = forecast.common.factor.panel.prefix
    differences = []
    leaks = []
    for t in range(2):
        for seed in range(5):
            actual = forecast.forecasts(doc, t, seed)
            fixed = forecast.forecasts(hold, t, seed)
            np.testing.assert_array_equal(actual[:, 9:], fixed[:, 9:])
            np.testing.assert_array_equal(fixed[:, :2], actual[:, 9:])
            np.testing.assert_array_equal(actual[:, [2, 6, 7]], fixed[:, [2, 6, 7]])
            diff = abs(actual - fixed)
            assert not np.where(post[:, None, :], 0.0, diff).any()
            changed = (
                (diff[[0, 2], :2] > 1e-12) & (doc["prob"][t, ..., None] > 0)
            ).any(3)
            counts = changed.sum((2, 3))
            assert counts.min() > 0
            differences.append(counts)
            # Intentionally reveal the seventh delivery bit at the sixth step.
            example = actual[0, 0]
            tested, err = prefix.audit(example, steps, flips)
            assert tested > 0 and err < 1e-10
            corrupted = example.copy()
            pos = steps[:, 5]
            corrupted[np.arange(len(steps)), :, pos] = (flips >> 6) & 1
            total, leaked = prefix.audit(corrupted, steps, flips)
            assert total == tested and leaked == 1.0
            leaks.append(leaked)
    assert original == forecast.digest(doc["indices"])
    return {
        "panel": 3456,
        "settings": len(leaks),
        "detected": sum(int(x == 1) for x in leaks),
        "order": ["Qwen4388", "Qwen4476"],
        "arms": ["internal", "direct"],
        "changedRequestsMin": np.min(differences, axis=0).tolist(),
        "changedRequestsMax": np.max(differences, axis=0).tolist(),
        "beforeSeventhMaxDifference": 0.0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))
