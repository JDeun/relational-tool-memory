"""R2216. Compare training with age alignment to applying it at inference only."""

import json
import sys

import numpy as np
import rtm_carry_online_current_elapsed_score as elapsed
import rtm_carry_online_current_matched_age as trial
import torch

prior = elapsed.prior
review = prior.review
ELAPSED = "a0eb6871c686a05f510f815923f4166537904ffc4ce70a9d89b00b763366ec89"
ADDED = (
    "arrivalInternal",
    "arrivalDirect",
    "arrivalMLP",
    "updateInternal",
    "updateDirect",
    "updateMLP",
)
NAMES = (*prior.NAMES, *ADDED)


def gates(rows):
    result = prior.gates(rows)
    result["paired"] = all(rows[k]["all"]["bounds"][0] > 0 for k in ADDED)
    result["pairedReturn"] = rows["arrivalInternal"]["returnedRule"]["bounds"][0] > 0
    return result


def validate(lock):
    p, s, use = prior.validate(lock, **trial.OPTIONS)
    assert prior.model.sha(trial.elapsed.PATH) == ELAPSED
    with np.load(trial.elapsed.PATH) as f:
        assert (
            str(f["source"]) == elapsed.LOCK
            and tuple(f["names"]) == trial.elapsed.NAMES
        )
        assert tuple(f["modes"]) == ("full", "time", "update")
        extra = f["forecast"]
    doc = trial.base.data.load(prior.controls.gate.scalar.LOCK)
    rows = trial.pairs(doc["test_x"], use)
    equal = (rows[:, 0] == rows[:, 1]).all((1, 2)).numpy()
    assert equal.any() and abs(s[:, use][:, equal]).max() < 1e-10
    all_p = np.concatenate((p, extra[0], extra[2]))
    assert len(all_p) == len(NAMES)
    return all_p, s, use


def report(lock):
    p, s, use = validate(lock)
    risk, masks = review.previous.risks(p)
    draws = review.paired.draws()
    rows = {
        k: {
            phase: review.paired.estimate(risk[i] - risk[0], draws, masks[phase])
            for phase in prior.prior.previous.PHASES
        }
        for i, k in enumerate(NAMES)
        if i
    }
    checks = gates(rows)
    possible = use & (abs(p[4] - p[NAMES.index("none")]) > 1e-12)
    moves = {
        k: {
            **prior.movement(v, possible),
            "switch": elapsed.switching(np.tanh(v), possible, 1e-12),
            "switch01": elapsed.switching(np.tanh(v), possible, 0.01),
        }
        for k, v in zip(trial.base.NAMES, s, strict=True)
    }
    return {
        "run": 2216,
        "source": lock,
        "weights": prior.model.sha(trial.WEIGHTS),
        "reference": ELAPSED,
        "names": list(NAMES),
        "draws": len(draws),
        "pairs": int(use.sum()),
        "movement": moves,
        "brier": risk.mean((1, 2, 3)).tolist(),
        "primary": rows,
        "gates": checks,
        "pass": all(checks.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
