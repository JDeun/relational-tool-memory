"""R2231. Fixed-read-count comparison with a broader first pass."""

import json
import sys

import numpy as np
import rtm_carry_online_current_asymmetric_score as asymmetric
import rtm_carry_online_current_explore_fit as trial
import rtm_carry_online_current_matched_age_score as prior
import torch

model = trial.base.model
review = prior.review
ASYM = "754cd2c984187ff614e7f04acb729fe56ae84fe36660f6ad60cf07941ef682e8"
INPUT = "489417574a7d3af8af882ac0dcb36d723fedcd2936b76bc91e44d3183b34d455"
EXTRA = (
    "originalInternal",
    "originalDirect",
    "originalMLP",
    "asymInternal",
    "asymArrivalMLP",
    "arrivalMLPEnd",
)
NAMES = (*prior.NAMES, *EXTRA)


def gates(rows):
    result = prior.gates(rows)
    result["wider"] = all(rows[k]["all"]["bounds"][0] > 0 for k in EXTRA)
    result["widerReturn"] = rows["originalInternal"]["returnedRule"]["bounds"][0] > 0
    return result


def validate(lock):
    p, s, use = prior.prior.validate(lock, **trial.OPTIONS)
    doc = trial.base.data.load(trial.data.scalar.LOCK)
    first = trial.data.load(INPUT, doc)
    with np.load(trial.WEIGHTS) as f:
        assert str(f["firstPass"]) == INPUT
    assert model.sha(trial.data.age.PATH) == asymmetric.freeze.ALIGNED
    assert model.sha(trial.data.age.elapsed.PATH) == prior.ELAPSED
    assert model.sha(asymmetric.freeze.PATH) == ASYM
    assert model.sha(asymmetric.trial.previous.PATH) == asymmetric.freeze.SIGNS
    with (
        np.load(trial.data.age.PATH) as g,
        np.load(trial.data.age.elapsed.PATH) as h,
        np.load(asymmetric.freeze.PATH) as a,
        np.load(asymmetric.trial.previous.PATH) as t,
    ):
        assert (
            tuple(g["names"]) == trial.base.NAMES
            and tuple(a["names"]) == asymmetric.trial.NAMES
        )
        r = h["forecast"]
        np.testing.assert_array_equal(g["forecast"][4], p[4])
        combined = np.concatenate(
            (
                p,
                r[0],
                r[2],
                g["forecast"][:3],
                a["forecast"][[3, 2]],
                t["endpoint"][2:3],
            )
        )
    assert len(combined) == len(NAMES)
    return combined, s, use, int(first["mask"].any((1, 2)).sum())


def report(lock):
    p, s, use, n = validate(lock)
    risk, masks = review.previous.risks(p)
    draws = review.paired.draws()
    rows = {
        k: {
            phase: review.paired.estimate(risk[i] - risk[0], draws, masks[phase])
            for phase in (
                asymmetric.prior.previous.PHASES
                if k == "none"
                else ("all", "returnedRule")
            )
        }
        for i, k in enumerate(NAMES)
        if i
    }
    checks = gates(rows)
    possible = use & (abs(p[4] - p[NAMES.index("none")]) > 1e-12)
    moves = {
        k: {
            **prior.prior.movement(v, possible),
            "switch": prior.elapsed.switching(np.tanh(v), possible, 1e-12),
            "switch01": prior.elapsed.switching(np.tanh(v), possible, 0.01),
        }
        for k, v in zip(trial.base.NAMES, s, strict=True)
    }
    return {
        "run": 2231,
        "source": lock,
        "weights": model.sha(trial.WEIGHTS),
        "firstPass": INPUT,
        "histories": n,
        "draws": len(draws),
        "pairs": int(use.sum()),
        "movement": moves,
        "brier": dict(zip(NAMES, risk.mean((1, 2, 3)).tolist(), strict=True)),
        "primary": rows,
        "gates": checks,
        "pass": all(checks.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
