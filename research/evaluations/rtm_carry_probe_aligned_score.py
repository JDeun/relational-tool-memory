"""R1889. Compare 28 readers after changing only training check selection."""

import json
import sys

import numpy as np
import rtm_carry_probe_aligned_fit as fit
import rtm_carry_probe_temporal_score as score
import torch

study = fit.study
REF = "2fda09408be028a98e51859d097981e993a913582bfaee0c12a8bc773293fc02"


def load(lock):
    assert study.sha(fit.PATH) == lock and study.sha(fit.data.PATH) == fit.LOCK
    old, later = score.load(fit.BASE)
    with (
        np.load(fit.PATH, allow_pickle=False) as f,
        np.load(study.PATH, allow_pickle=False) as ref,
    ):
        assert str(f["source"]) == fit.LOCK and str(f["prior"]) == fit.BASE
        for k in ("held", "names", "lag", "ordinary", "checkNames", "schedule"):
            np.testing.assert_array_equal(f[k], ref[k])
        assert f["weights"].shape == (5, 2, 8, 8) and f["loss"].shape == (5, 64)
        assert np.isfinite(f["weights"]).all() and np.isfinite(f["loss"]).all()
        assert f["checks"].shape == (6,) and np.max(abs(f["checks"])) < 1e-8
        for k, v in zip(study.KINDS, f["predictions"], strict=True):
            assert v.shape == (2, 15746) and 0 <= v.min() <= v.max() <= 1
            p = old["update"].copy()
            p[:, later] = v
            old["aligned_" + k] = p
    assert len(old) == 28
    return old, later


def report(lock):
    forecasts, later = load(lock)
    ref = study.PATH.with_name("rtm-autoresearch-1883-temporal.json")
    assert study.sha(ref) == REF
    old = json.loads(ref.read_bytes())
    rows, passed = score.grade(
        forecasts,
        later,
        *score.prev.direct.load()[2:],
        "aligned_internal",
        ("keep", "update", "internal", "aligned_direct", "aligned_mixed"),
        old,
    )
    test = rows["mixture"]["gains"]
    predicted = (
        test["internal"]["change"]["mean"] > 0
        and min(test["aligned_direct"]["panels"]) < 0.0005
    )
    return {
        "run": 1889,
        "source": lock,
        "previous": REF,
        "results": rows,
        "newTargets": 0,
        "development": True,
        "pass": passed,
        "predictionMet": bool(predicted),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
