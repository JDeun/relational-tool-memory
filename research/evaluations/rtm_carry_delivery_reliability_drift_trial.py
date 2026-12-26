"""R2034. Check whether storing changes since first selection helps prediction."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_drift as study
import rtm_carry_delivery_reliability_reuse as reuse
import torch

model = study.model
trial = reuse.trial
RIDGE = "7498879c58b527b7bb31979e3c3754561ef64adbaef3608ed77cc9394bf4b4a1"
OLD = "3ee8c64c8c36ea4eaaf19aace9744b0a1e1fe9d30ea513977770ca66ef21b7b2"
NAMES = (*model.KINDS, "ridge", "previous", "erased", "keep")


def restore(lock):
    assert (
        trial.sha(study.PATH) == lock
        and trial.sha(study.RIDGE) == RIDGE
        and trial.sha(study.train.PATH) == OLD
    )
    with (
        patch.object(model, "PATH", study.PATH),
        patch.object(model, "apply_score", study.direct.project),
    ):
        pred, signals = trial.restore(lock)
    _, (x, state, keep, valid), *_ = study.inputs()
    with np.load(study.PATH, allow_pickle=False) as f:
        assert str(f["arm"]) == "drift"
        assert (
            f["divisors"].shape == (6,)
            and np.isfinite(f["divisors"]).all()
            and (f["divisors"] >= 1e-8).all()
        )
        s = torch.from_numpy(f["erased"])
        assert s.shape == valid.shape and not s[~valid].any()
        erased = study.direct.project(state, s, keep).numpy()
        np.testing.assert_array_equal(erased, f["counterfactual"])
    with np.load(study.train.PATH, allow_pickle=False) as f:
        previous = f["forecast"][0]
        np.testing.assert_array_equal(
            previous[~valid.numpy()], keep.numpy()[~valid.numpy()]
        )
    with np.load(study.RIDGE, allow_pickle=False) as f:
        ref = study.regression()
        assert set(f.files) == set(ref)
        for k, v in ref.items():
            if np.issubdtype(v.dtype, np.number):
                np.testing.assert_allclose(v, f[k], atol=1e-12, rtol=0)
            else:
                np.testing.assert_array_equal(v, f[k])
        ridge = f["forecast"]
    audit, left, right, _, _, _, groups = reuse.inputs()
    same = (x == study.erase(x)).all(-1).all(-1).numpy()
    assert same[groups["first"]].all()
    np.testing.assert_allclose(pred[0][same], erased[same], rtol=0, atol=1e-10)
    p = np.concatenate(
        [pred[:-1], ridge[None], previous[None], erased[None], pred[-1:]]
    )
    audit["max"]["drift"] = reuse.discrepancy(x.numpy(), left, right, 1e-10)
    audit["max"]["scores"] = reuse.discrepancy(
        np.moveaxis(signals, 0, -1), left, right, 1e-8
    )
    audit["max"]["predictions"] = reuse.discrepancy(
        np.moveaxis(p, 0, -1), left, right, 1e-10
    )
    return p, audit, groups


def report(lock):
    p, audit, groups = restore(lock)
    y, masks = trial.trial.evidence()
    draws = trial.prior.paired.draws()
    risk = (p - y) ** 2
    diff = risk[-2] - risk[0]
    effects = {k: reuse.measure(diff, v, draws) for k, v in groups.items()}
    cases = {}
    costs = {}
    for k, w in trial.prior.WEIGHTS.items():
        a = costs[k] = trial.trial.average(risk, w)
        gain = {
            n: trial.prior.paired.estimate(a[i] - a[0], draws, masks["all"])
            for i, n in enumerate(NAMES)
            if i
        }
        assert gain["relationOff"] == gain["keep"]
        cases[k] = {
            "brier": dict(zip(NAMES, a.mean((1, 2, 3)).tolist(), strict=True)),
            "gain": gain,
        }
    assert (
        abs(
            sum(v["contribution"] for v in effects.values())
            - cases["mixture"]["gain"]["erased"]["mean"]
        )
        < 1e-12
    )
    with patch.object(trial.prior, "NAMES", NAMES):
        panels = [
            trial.prior.grade(
                costs["mixture"][:, j],
                costs["original"][:, j],
                {k: v[j] for k, v in masks.items()},
                draws[:, 128 * j : 128 * (j + 1)],
            )
            for j in range(3)
        ]
    passed = all(p["pass"] for p in panels)
    return {
        "run": 2034,
        "development": True,
        "newTargets": 0,
        "source": lock,
        "direct": RIDGE,
        "previous": OLD,
        "cases": cases,
        "panels": panels,
        "audit": audit,
        "erasure": effects,
        "pass": passed,
        "predictionMet": effects["new"]["conditional"] > 0 and not passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
