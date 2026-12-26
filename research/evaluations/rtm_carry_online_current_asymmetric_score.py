"""R2223. Paired test of directional calibration against frozen controls."""

import json
import sys

import numpy as np
import rtm_carry_online_current_asymmetric_freeze as freeze
import torch

trial = freeze.trial
prior = trial.scalar.previous
review = prior.review
SCALAR = "3f2f8c47c3feef10948a72163c59d1d0c16f2e36e1105fa46c92dfb19e3a442d"
NAMES = (
    *trial.NAMES,
    "relationOff",
    "continuous",
    "scalar",
    "internalEnd",
    "arrivalMLPEnd",
    "none",
)
MAIN = "alignedInternal"
RETURN = ("alignedDirect", "alignedMLP", "relationOff")
ALL = (*RETURN, "continuous", "scalar", "internalEnd", "arrivalMLPEnd")


def gates(rows):
    return {
        "overall": all(rows[k]["all"]["bounds"][0] > 0 for k in ALL),
        "return": all(rows[k]["returnedRule"]["bounds"][0] > 0 for k in RETURN),
        "protected": all(rows["none"][k]["mean"] >= 0 for k in prior.previous.PROTECT),
    }


def validate(lock):
    assert trial.model.sha(freeze.PATH) == lock
    with np.load(freeze.PATH) as f:
        source = str(f["source"])
        for k, v in freeze.prepare(source).items():
            np.testing.assert_array_equal(f[k], v)
        x = f["forecast"]
    assert trial.model.sha(trial.age.PATH) == freeze.ALIGNED
    assert trial.model.sha(trial.scalar.PATH) == SCALAR
    with (
        np.load(trial.age.PATH) as g,
        np.load(trial.scalar.PATH) as h,
        np.load(trial.previous.PATH) as t,
    ):
        q = g["forecast"]
        assert (
            tuple(g["names"]) == trial.base.NAMES
            and tuple(t["names"]) == trial.previous.NAMES
        )
        end = t["endpoint"]
        base = trial.base.data.load(trial.scalar.LOCK)
        np.testing.assert_array_equal(q[4], base["test_keep"])
        p = np.concatenate(
            [
                x,
                np.stack(
                    (q[4], q[0], h["forecast"], end[3], end[2], base["test_base"])
                ),
            ]
        )
    assert len(p) == len(NAMES)
    return source, p


def report(lock):
    source, p = validate(lock)
    raw, masks = review.previous.risks(p)
    risk = dict(zip(NAMES, raw, strict=True))
    draws = review.paired.draws()

    def compare(k, candidate, phases):
        diff = risk[k] - risk[candidate]
        return {
            phase: review.paired.estimate(diff, draws, masks[phase]) for phase in phases
        }

    rows = {
        k: compare(
            k, MAIN, prior.previous.PHASES if k == "none" else ("all", "returnedRule")
        )
        for k in NAMES
        if k != MAIN
    }
    checks = gates(rows)
    return {
        "run": 2223,
        "source": lock,
        "training": source,
        "draws": len(draws),
        "primary": rows,
        "gates": checks,
        "pass": all(checks.values()),
        "brier": {k: float(v.mean()) for k, v in risk.items()},
        "endpointOverKeep": compare(
            "relationOff", "arrivalMLPEnd", ("all", "returnedRule")
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
