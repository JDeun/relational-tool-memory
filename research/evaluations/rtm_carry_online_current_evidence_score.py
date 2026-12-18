"""R2191. Charge identical decisions equally and test reversible evidence weighting."""

import json
import sys

import numpy as np
import rtm_carry_online_current_evidence as trial
import torch

previous = trial.previous
review = previous.review


def rates(w, lag, wrong):
    def average(mask):
        return float((mask @ review.select.WEIGHT).mean())

    arrived = (lag == 0).any(-1) & ~wrong
    down = w.min(-1) < 1 - 1e-12
    rebound = (w - np.minimum.accumulate(w, axis=-1)).max(-1) > 1e-12
    assert not (down & ~arrived).any() and not (rebound & ~down).any()
    return {
        "confirmed": average(arrived),
        "reduced": average(down),
        "rebounded": average(rebound),
        "reboundedGivenReduction": average(rebound) / average(down)
        if down.any()
        else None,
    }


def report(lock):
    assert trial.model.sha(trial.PATH) == lock
    data = trial.prepare()
    with np.load(trial.PATH) as f:
        assert set(f.files) == set(data)
        for k, v in data.items():
            np.testing.assert_array_equal(f[k], v)
    saved = trial.archive()
    w = trial.weights(data["u"], saved["lag"], saved["wrong"])
    vals = np.concatenate((saved["forecast"][:, [0, 2]], data["forecast"]), axis=1)
    raw, masks = review.previous.risks(
        np.concatenate([saved["base"][None], vals.reshape(-1, 384, 9, 64)])
    )
    risk = raw[1:].reshape(2, 5, 3, 128, 64)
    draws = review.paired.draws()
    rows = {}

    def effects(delta):
        return {
            k: review.paired.estimate(delta, draws, masks[k]) for k in previous.PHASES
        }

    for i, policy in enumerate(trial.decay.POLICIES):
        policy_rows = {}
        for j, mode in enumerate(trial.NAMES):
            value = risk[i, j + 2]
            row = {
                "overPersistent": effects(risk[i, 0] - value),
                "overTime": effects(risk[i, 1] - value),
                "overNone": effects(raw[0] - value),
                "rates": rates(w[i, j], saved["lag"][i], saved["wrong"][i]),
            }
            row["gates"] = {
                **previous.gates(row),
                "overTime": row["overTime"]["all"]["bounds"][0] > 0,
            }
            policy_rows[mode] = row
        rows[policy] = policy_rows
    gates = rows["internal"]["ratio"]["gates"]
    return {
        "run": 2191,
        "source": lock,
        "validation": data["errors"].max(axis=0).tolist(),
        "draws": len(draws),
        "rows": rows,
        "gates": gates,
        "pass": all(gates.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
