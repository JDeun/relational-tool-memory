"""R2022. Evaluate both locked policies and contrast their paired errors."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_retention as study
import rtm_carry_delivery_reliability_trial as trial
import torch
from rtm_carry_delivery_reliability_teacher import BASELINE


def validate(arm, lock):
    path = study.output(arm)
    assert trial.sha(path) == lock
    with np.load(path, allow_pickle=False) as f:
        assert str(f["arm"]) == arm
        d = f["divisors"]
        assert d.shape == (6,) and np.isfinite(d).all() and np.all(d >= 1e-8)
        if arm == "first":
            with np.load(study.source.PATH, allow_pickle=False) as s:
                idx = study.first_index(s["test_slot"])
            scores = f["scores"]
            np.testing.assert_allclose(
                scores, np.take_along_axis(scores, idx[None], axis=3), atol=1e-8, rtol=0
            )
    with patch.object(study.model, "PATH", path):
        pred, _ = trial.restore(lock)
    return d, pred


def report(first, current):
    locks = {"first": first, "current": current}
    d, p = validate("first", first)
    e, q = validate("current", current)
    np.testing.assert_array_equal(d, e)
    old, _ = trial.restore(BASELINE)
    for v in (p, q):
        np.testing.assert_array_equal(v[-1], old[-1])
    results = {}
    for k, lock in locks.items():
        with patch.object(study.model, "PATH", study.output(k)):
            r = trial.report(lock)
        del r["predictionMet"], r["run"]
        results[k] = r
    y, masks = trial.trial.evidence()
    w = trial.prior.WEIGHTS["mixture"]
    draws = trial.prior.paired.draws()
    risk = trial.trial.average((np.stack([p[0], q[0], old[0]]) - y) ** 2, w)
    pairs = {
        key: trial.prior.paired.estimate(risk[j] - risk[i], draws, masks["all"])
        for i, j, key in [
            (0, 1, "firstVsCurrent"),
            (0, 2, "firstVs2014"),
            (1, 2, "currentVs2014"),
        ]
    }
    original = float(trial.trial.average(np.abs(old[:1] - old[-1]), w).mean())
    primary = results["first"]
    return {
        "run": 2022,
        "newTargets": 0,
        "development": True,
        "baseline": BASELINE,
        "arms": results,
        "divisors": d.tolist(),
        "gain": pairs,
        "originalMagnitude": original,
        "pass": primary["pass"],
        "predictionMet": bool(
            primary["cases"]["mixture"]["magnitude"]["internal"] > original
            and pairs["firstVsCurrent"]["mean"] <= 0
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, indent=2, allow_nan=False))
