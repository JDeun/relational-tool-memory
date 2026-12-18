"""R1892. Grade the polarity-aligned reader against all 32 controls."""

import json
import sys

import numpy as np
import rtm_carry_probe_aligned_score as previous
import rtm_carry_probe_invariant as run
import torch

study = run.study
REF = "8b14a56a786253e4e9d5c73931e2cb41186c6ce340a8a42b288853143593d26b"


def load(lock):
    pred, later = previous.load(run.LOCK)
    assert study.sha(run.PATH) == lock
    with (
        np.load(run.PATH, allow_pickle=False) as f,
        np.load(run.fit.PATH, allow_pickle=False) as old,
    ):
        assert str(f["prior"]) == run.LOCK
        for k in (
            "source",
            "held",
            "names",
            "lag",
            "ordinary",
            "checkNames",
            "schedule",
        ):
            np.testing.assert_array_equal(f[k], old[k])
        for k in ("weights", "loss", "checks", "predictions"):
            assert f[k].shape == old[k].shape and np.isfinite(f[k]).all()
        assert np.max(abs(f["checks"])) < 1e-8
        for k, v in zip(study.KINDS, f["predictions"], strict=True):
            assert 0 <= v.min() <= v.max() <= 1
            p = pred["update"].copy()
            p[:, later] = v
            pred["invariant_" + k] = p
    assert len(pred) == 33
    return pred, later


def report(lock):
    pred, later = load(lock)
    ref = run.PATH.with_name("rtm-autoresearch-1889-aligned-fit.json")
    assert study.sha(ref) == REF
    rows, passed = previous.score.grade(
        pred,
        later,
        *previous.score.prev.direct.load()[2:],
        "invariant_internal",
        ("keep", "update", "aligned_internal", "invariant_direct", "invariant_mixed"),
        json.loads(ref.read_bytes()),
    )
    test = rows["mixture"]["gains"]
    predicted = (
        test["aligned_internal"]["fault"]["mean"] > 0
        and min(test["invariant_direct"]["panels"]) < 0.0005
    )
    return {
        "run": 1892,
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
