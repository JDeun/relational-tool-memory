"""R1896. Contrast contextual writes with reverse, neutral and matched direct readers."""

import json
import sys

import numpy as np
import rtm_carry_probe_context as run
import rtm_carry_probe_impact_score as previous
import torch

study = run.study
score = previous.score
REF = "210b38db6885b258c70147cf7766ace43211475738c1c8b350816ab57ce9fca4"
BASELINES = (
    "keep",
    "update",
    "invariant_internal",
    "context_direct",
    "context_mixed",
    "context_reverse",
    "context_exchanged",
    "context_neutral",
)


def load(lock):
    pred, later = previous.load(run.LOCK)
    assert study.sha(run.PATH) == lock
    fit = run.prior.fit
    tx, _, _ = study.training(fit.data.PATH, fit.LOCK, fit.data.LOCK)
    hx, _, _ = study.held()
    with (
        np.load(run.PATH, allow_pickle=False) as f,
        np.load(run.prior.PATH, allow_pickle=False) as old,
    ):
        assert str(f["prior"]) == run.LOCK and tuple(f["names"]) == run.READS
        assert tuple(f["trained"]) == run.KINDS and tuple(f["prompts"]) == run.PROMPTS
        for k in ("source", "held", "lag", "checkNames", "ordinary", "schedule"):
            np.testing.assert_array_equal(f[k], old[k])
        for k, shape in (
            ("weights", (6, 2, 8, 8)),
            ("loss", (6, 64)),
            ("checks", (3, 6)),
            ("predictions", (8, 2, 15746)),
        ):
            assert f[k].shape == shape and np.isfinite(f[k]).all()
        assert np.max(abs(f["checks"])) < 1e-8
        np.testing.assert_array_equal(f["trainContext"], run.direction(tx).numpy())
        np.testing.assert_array_equal(f["heldContext"], run.direction(hx).numpy())
        neutral = f["heldContext"] == 0
        for k, v in zip(run.READS, f["predictions"], strict=True):
            assert 0 <= v.min() <= v.max() <= 1
            if k in ("exchanged", "neutral"):
                raw = f["predictions"][0]
                np.testing.assert_allclose(v[neutral], raw[neutral], rtol=0, atol=1e-10)
                assert np.any(abs(v[~neutral] - raw[~neutral]) > 1e-9)
            p = pred["update"].copy()
            p[:, later] = v
            pred["context_" + k] = p
    assert len(pred) == 46
    return pred, later


def report(lock):
    pred, later = load(lock)
    ref = run.PATH.with_name("rtm-autoresearch-1894-impact.json")
    assert study.sha(ref) == REF
    rows, passed = score.grade(
        pred,
        later,
        *score.prev.direct.load()[2:],
        "context_internal",
        BASELINES,
        json.loads(ref.read_bytes()),
    )
    test = rows["mixture"]["gains"]
    predicted = (
        test["context_exchanged"]["change"]["mean"] > 0
        and min(test["context_mixed"]["panels"]) < 0.0005
    )
    return {
        "run": 1896,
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
