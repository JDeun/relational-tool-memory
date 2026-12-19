"""R2015. Paired tool gains for continuous changes to a single reported error probability."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_policy as model
import rtm_carry_delivery_replay_trial as trial
import torch

prior = trial.prior
sha = model.source.sha
NAMES = (*model.KINDS, "keep")


def restore(lock):
    assert sha(model.PATH) == lock
    _, held, _, weight, order = model.inputs()
    _, state, keep, valid = held
    with np.load(model.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == model.LOCK
        assert (
            tuple(f["names"]) == model.KINDS and str(f["prompt"]) == model.prompt.PROMPT
        )
        np.testing.assert_array_equal(f["ids"], model.prompt.IDS)
        np.testing.assert_array_equal(f["schedule"], order.numpy())
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        np.testing.assert_array_equal(weight.numpy(), prior.WEIGHTS["mixture"])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        assert f["loss"].shape == (6, 128) and np.isfinite(f["loss"]).all()
        for k in model.KINDS[:-1]:
            assert f[k + "_weights"].shape == model.policy.initial(k).shape
            assert np.isfinite(f[k + "_weights"]).all()
        scores = torch.from_numpy(f["scores"])
        pred = f["forecast"]
    assert scores.shape == (7, 384, 9, 64) and scores.isfinite().all()
    assert not scores[-1].any() and not scores[:, ~valid].any()
    ref = model.apply_score(state, scores, keep).numpy()
    np.testing.assert_allclose(pred, ref, rtol=0, atol=2e-14)
    np.testing.assert_array_equal(pred[-1], keep.numpy())
    assert -1e-12 <= pred.min() <= pred.max() <= 1 + 1e-12
    return np.concatenate([pred, keep.numpy()[None]]), scores.numpy()


def report(lock):
    pred, scores = restore(lock)
    y, masks = trial.evidence()
    loss = (pred - y) ** 2
    draws = prior.paired.draws()
    assert sha(trial.REFERENCE) == trial.KEY
    old = json.loads(trial.REFERENCE.read_text())
    stats = {}
    costs = {}
    for k, w in prior.WEIGHTS.items():
        a = costs[k] = trial.average(loss, w)
        assert abs(a[-1].mean() - old["cases"][k]["brier"]["keep"]) < 1e-12
        diff = trial.average(np.abs(pred - pred[-1]), w)
        gain = {
            name: prior.paired.estimate(a[i] - a[0], draws, masks["all"])
            for i, name in enumerate(NAMES)
            if i
        }
        assert gain["relationOff"] == gain["keep"]
        stats[k] = {
            "gain": gain,
            "brier": dict(zip(NAMES, a.mean((1, 2, 3)).tolist(), strict=True)),
            "magnitude": dict(zip(NAMES, diff.mean((1, 2, 3)).tolist(), strict=True)),
        }
    mix = costs["mixture"]
    np.testing.assert_allclose(
        mix, 0.5 * (costs["original"] + costs["equal"]), rtol=0, atol=1e-12
    )
    with patch.object(prior, "NAMES", NAMES):
        panels = [
            prior.grade(
                mix[:, i],
                costs["original"][:, i],
                {k: m[i] for k, m in masks.items()},
                draws[:, 128 * i : 128 * (i + 1)],
            )
            for i in range(3)
        ]
    return {
        "run": 2015,
        "newTargets": 0,
        "development": True,
        "source": lock,
        "cases": stats,
        "panels": panels,
        "ablationMax": float(abs(scores[-1]).max()),
        "predictionMet": max(p["gains"]["keep"]["mean"] for p in panels) > 0
        and min(p["gains"]["mlp"]["mean"] for p in panels) < 0.0005,
        "pass": all(p["pass"] for p in panels),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
