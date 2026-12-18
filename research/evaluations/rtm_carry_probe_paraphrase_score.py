"""R1902. Fixed-length paraphrases with no target-specific selection."""

import json
import sys

import numpy as np
import rtm_carry_probe_paraphrase as run
import rtm_carry_probe_prefix_score as previous
import torch

study = run.study
REF = "8104d1d143dd2342e2ce42978f0f9233a6881952608fe13f88f60d22ad8b2755"
BASELINES = previous.BASELINES + (
    "prefix_internal",
    "front_internal_reverse",
    "front_internal_neutral",
    "back_internal_same",
    "back_internal_reverse",
    "back_internal_neutral",
    "front_mixed_same",
)


def load(lock):
    pred, later = previous.load(run.LOCK)
    assert study.sha(run.PATH) == lock
    with (
        np.load(run.PATH, allow_pickle=False) as f,
        np.load(run.prior.PATH, allow_pickle=False) as old,
    ):
        run.validate(f, old)
        a = f["all"]
        for name, v in run.selections(a, f["heldContext"]).items():
            p = pred["update"].copy()
            p[:, later] = v
            pred[name] = p
    assert len(pred) == 65
    return pred, later, a


def report(lock):
    pred, later, a = load(lock)
    ref = run.PATH.with_name("rtm-autoresearch-1899-prefix.json")
    assert study.sha(ref) == REF
    labels = previous.score.prev.direct.load()[2:]
    rows, passed = previous.score.grade(
        pred,
        later,
        *labels,
        "front_internal_same",
        BASELINES,
        json.loads(ref.read_bytes()),
    )
    test = rows["mixture"]["gains"]["front_internal_reverse"]
    predicted = test["later"]["mean"] > 0 and min(test["panels"]) < 0.0005
    y = labels[1][later]
    diagnostic = {}
    for i, key in enumerate(("front_internal_same", "back_internal_same")):
        _joint, shared, free, _arb = previous.envelope.bounds(a[i, 0], y)
        risk = previous.envelope.mixture((pred[key][:, later] - y) ** 2)
        assert (free <= risk + 1e-12).all()
        data = np.zeros(later.shape)
        data[later] = risk - free
        diagnostic[key] = {
            "deliveryFree": float(np.mean(risk - free)),
            "shared": float(np.mean(risk - shared)),
            "panels": (data.sum((1, 2)) / later.sum((1, 2))).tolist(),
        }
    return {
        "run": 1902,
        "source": lock,
        "previous": REF,
        "development": True,
        "newTargets": 0,
        "results": rows,
        "hindsightOnly": diagnostic,
        "pass": passed,
        "predictionMet": predicted,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
