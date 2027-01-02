"""R2027. Check tool residuals against the direct controls and current-use training."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_residual as train
import rtm_carry_delivery_reliability_reuse as reuse
import torch

direct = train.direct
model = train.model
trial = reuse.trial
RIDGE = "307c6d1132570e88b057a85840f53c4c4816d9556f066953eb74ef3a8657417f"
NAMES = (*model.KINDS, "ridge", "current", "keep")


def restore(lock, prior):
    assert trial.sha(train.PATH) == lock and trial.sha(direct.PATH) == RIDGE
    assert trial.sha(reuse.REFERENCE) == prior
    old = json.loads(reuse.REFERENCE.read_text())
    tag = old["arms"]["current"]["source"]
    d, reference = reuse.paired.validate("current", tag)
    with np.load(train.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(d, f["divisors"])
        assert str(f["arm"]) == "residual"
    with (
        patch.object(model, "PATH", train.PATH),
        patch.object(model, "apply_score", direct.project),
    ):
        pred, s = trial.restore(lock)
    with np.load(direct.PATH, allow_pickle=False) as f:
        doc = direct.prepare()
        assert set(f.files) == set(doc)
        for key, val in doc.items():
            if np.issubdtype(val.dtype, np.number):
                np.testing.assert_allclose(val, f[key], atol=1e-12, rtol=0)
            else:
                np.testing.assert_array_equal(val, f[key])
        ridge = f["forecast"]
    np.testing.assert_array_equal(reference[-1], pred[-1])
    with np.load(model.source.PATH, allow_pickle=False) as f:
        state = torch.from_numpy(f["test_state"])
        keep = torch.from_numpy(f["test_keep"])
    limited = direct.project(state, torch.from_numpy(s[0]), keep, True).numpy()
    assert (np.abs(limited - pred[-1]) <= np.abs(pred[0] - pred[-1]) + 2e-12).all()
    audit, left, right, *_ = reuse.inputs()
    for k, v in (("signal", s), ("pred", pred), ("ridge", ridge[None])):
        audit["max"][k] = reuse.discrepancy(
            np.moveaxis(v, 0, -1), left, right, 1e-8 if k == "signal" else 1e-10
        )
    return (
        np.concatenate([pred[:-1], ridge[None], reference[:1], pred[-1:]]),
        limited,
        audit,
    )


def report(lock, prior):
    pred, limited, audit = restore(lock, prior)
    y, masks = trial.trial.evidence()
    draws = trial.prior.paired.draws()
    risk = (pred - y) ** 2
    costs = {}
    rows = {}
    for k, w in trial.prior.WEIGHTS.items():
        c = costs[k] = trial.trial.average(risk, w)
        mean = c.mean((1, 2, 3))
        magnitude = trial.trial.average(abs(pred - pred[-1]), w).mean((1, 2, 3))
        gain = {
            name: trial.prior.paired.estimate(c[j] - c[0], draws, masks["all"])
            for j, name in enumerate(NAMES)
            if j
        }
        assert gain["relationOff"] == gain["keep"]
        rows[k] = {
            "brier": dict(zip(NAMES, mean.tolist(), strict=True)),
            "magnitude": dict(zip(NAMES, magnitude.tolist(), strict=True)),
            "gain": gain,
        }
    mix = costs["mixture"]
    np.testing.assert_allclose(
        mix, 0.5 * (costs["original"] + costs["equal"]), rtol=0, atol=1e-12
    )
    with patch.object(trial.prior, "NAMES", NAMES):
        panels = [
            trial.prior.grade(
                mix[:, j],
                costs["original"][:, j],
                {k: v[j] for k, v in masks.items()},
                draws[:, 128 * j : 128 * (j + 1)],
            )
            for j in range(3)
        ]
    short = trial.trial.average(((limited - y) ** 2)[None], reuse.W)[0]
    expansion = trial.prior.paired.estimate(short - mix[0], draws, masks["all"])
    m = rows["mixture"]["magnitude"]
    return {
        "run": 2027,
        "newTargets": 0,
        "development": True,
        "source": lock,
        "previous": prior,
        "direct": RIDGE,
        "audit": audit,
        "cases": rows,
        "panels": panels,
        "fullVsLimited": expansion,
        "predictionMet": m["internal"] > m["current"]
        and min(expansion["panelSums"]) < 0,
        "pass": all(p["pass"] for p in panels),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, indent=2, allow_nan=False))
