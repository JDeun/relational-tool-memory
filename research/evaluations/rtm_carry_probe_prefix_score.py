"""R1899 and R1900. Test whether preceding evidence changes correction accuracy."""

import json
import sys

import numpy as np
import rtm_carry_probe_context_bound as envelope
import rtm_carry_probe_prefix as run
import torch

previous = envelope.trial
score = previous.score
study = previous.study
REF = "339df7688bb70d1e6f6eca8062740a87f9cd220f1d1f7de0ec17e9ef04a65a91"
BOUND = "f11bbcdf2f919841454dbd1dc544ac4845695a8c4a019ece8eb869c2edbff624"
BASELINES = (
    "keep",
    "update",
    "invariant_internal",
    "context_internal",
    "context_direct",
    "prefix_mixed",
    "prefix_reverse",
    "prefix_exchanged",
    "prefix_neutral",
)


def load(lock):
    pred, later = previous.load(run.LOCK)
    assert study.sha(run.PATH) == lock
    with (
        np.load(run.PATH, allow_pickle=False) as f,
        np.load(run.prior.PATH, allow_pickle=False) as old,
    ):
        assert str(f["prior"]) == run.LOCK
        run.compare(f, old)
        for k in ("checks", "loss", "weights", "predictions"):
            assert f[k].shape == old[k].shape and np.isfinite(f[k]).all()
        assert np.max(abs(f["checks"])) < 1e-8
        neutral = f["heldContext"] == 0
        for k, v in zip(run.prior.READS, f["predictions"], strict=True):
            assert 0 <= v.min() <= v.max() <= 1
            if k == "direct":
                np.testing.assert_array_equal(v, pred["context_direct"][:, later])
                continue
            if k in ("exchanged", "neutral"):
                np.testing.assert_allclose(
                    v[neutral], f["predictions"][0][neutral], rtol=0, atol=1e-10
                )
            p = pred["update"].copy()
            p[:, later] = v
            pred["prefix_" + k] = p
    assert len(pred) == 53
    return pred, later


def report(lock, mode):
    pred, later = load(lock)
    if mode == "bound":
        ref = run.PATH.with_name("rtm-autoresearch-1897-context-bound.json")
        assert study.sha(ref) == BOUND
        old = json.loads(ref.read_bytes())["gains"]["context_internal"]["free"]["later"]
        result = envelope.evaluate(pred, later, "prefix_", "context_direct")
        new = result["gains"]["prefix_internal"]["free"]["later"]
        return {
            "run": 1900,
            "source": lock,
            "previous": BOUND,
            **result,
            "gainRatio": new / old,
            "predictionMet": new > 2 * old,
        }
    assert mode == "score"
    ref = run.PATH.with_name("rtm-autoresearch-1896-context.json")
    assert study.sha(ref) == REF
    rows, passed = score.grade(
        pred,
        later,
        *score.prev.direct.load()[2:],
        "prefix_internal",
        BASELINES,
        json.loads(ref.read_bytes()),
    )
    predicted = min(rows["mixture"]["gains"]["context_internal"]["panels"]) < 0.0005
    return {
        "run": 1899,
        "source": lock,
        "previous": REF,
        "development": True,
        "newTargets": 0,
        "results": rows,
        "pass": passed,
        "predictionMet": predicted,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, allow_nan=False))
