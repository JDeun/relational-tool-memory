"""R1894. Unweighted evaluation of the impact-weighted RTM readers."""

import json
import sys

import numpy as np
import rtm_carry_probe_impact as run
import rtm_carry_probe_invariant_score as previous
import torch

study = run.study
score = previous.previous.score
REF = "217350edfc2e19021fe7b858f4e591a08bac867f81c3b537986aff4c020b8c59"


def load(lock):
    pred, later = previous.load(run.LOCK)
    previous.extend(
        pred, later, run.PATH, lock, run.previous.PATH, run.LOCK, "impact_", 38
    )
    with np.load(run.PATH, allow_pickle=False) as f:
        _, b, _ = study.training(run.fit.data.PATH, run.fit.LOCK, run.fit.data.LOCK)
        np.testing.assert_array_equal(f["sample_weight"], run.weights(b).numpy())
    return pred, later


def report(lock):
    pred, later = load(lock)
    ref = run.PATH.with_name("rtm-autoresearch-1892-invariant.json")
    assert study.sha(ref) == REF
    rows, passed = score.grade(
        pred,
        later,
        *score.prev.direct.load()[2:],
        "impact_internal",
        ("keep", "update", "invariant_internal", "impact_direct", "impact_mixed"),
        json.loads(ref.read_bytes()),
    )
    test = rows["mixture"]["gains"]
    predicted = (
        test["invariant_internal"]["change"]["mean"] > 0
        and min(test["impact_direct"]["panels"]) < 0.0005
    )
    return {
        "run": 1894,
        "source": lock,
        "previous": REF,
        "development": True,
        "newTargets": 0,
        "results": rows,
        "pass": passed,
        "predictionMet": bool(predicted),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
