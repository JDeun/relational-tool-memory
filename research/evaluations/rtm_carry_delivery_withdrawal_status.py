"""R1999. Diagnose the contribution of correct and corrupted records to withdrawal."""

import json

import numpy as np
import rtm_carry_delivery_withdrawal as old
import torch

run = old.run
trial = old.study.study.trial
sha = old.study.study.tree.sha
KEYS = (
    "joint",
    "upper",
    "wrongOnly",
    "correctOnly",
    "nearest",
    "nearestWrong",
    "cleanInput",
)
LOCK = "403f207dd02deb0b1cba9470c25bfe3bae91466a8f2d021d0f1038ff2fbf9cf7"


def decisions(pred, clean, flags):
    # This diagnostic reveals delivery status. Never use target y here.
    assert flags.shape == pred.shape[1:2] + (len(pred) - 1,)
    distance = np.abs(pred - clean)
    wrong = np.vstack([np.ones(len(flags), bool), flags.T])
    correct = np.vstack([np.ones(len(flags), bool), ~flags.T])
    picks = []
    for mask in (np.ones_like(wrong), wrong):
        k = np.where(mask[..., None], distance, np.inf).argmin(0)
        picks.append(np.take_along_axis(pred, k[None], axis=0)[0])
    return wrong, correct, picks


def terms(pred, clean, flags, y):
    wrong, correct, picks = decisions(pred, clean, flags)
    loss = (pred - y) ** 2
    keep = loss[0]
    all_gain = keep - loss.min(0)
    bounds = []
    for mask in (wrong, correct):
        bounds.append(keep - np.where(mask[..., None], loss, np.inf).min(0))
    np.testing.assert_array_equal(np.maximum(*bounds), all_gain)
    near, restricted = [keep - (a - y) ** 2 for a in picks]
    assert np.all(near <= all_gain + 1e-15) and np.all(restricted <= bounds[0] + 1e-15)
    return np.stack(
        [keep, all_gain, *bounds, near, restricted, keep - (clean - y) ** 2]
    )


def report():
    ref = old.PATH.with_name("rtm-autoresearch-1995-withdrawal-bound.json")
    assert sha(ref) == LOCK
    prev = json.loads(ref.read_text())
    assert sha(old.PATH) == prev["source"]
    doc, base, p, den, choices = old.prepare()
    old.verify(doc)
    _, _, _, y, _, _ = trial.prior.prev.source.direct.load()
    q = trial.scenarios()
    w = np.stack([q[-1], q[[4, 5]].mean(0)])
    results = []
    for i, target in enumerate(y.reshape(-1, 64)):
        idx = run.indices(base["steps"][i], base["offsets"][i], base["original"][i])[0]
        clean = base["predictions"][0, idx]
        pred = old.forecasts(base, p, den, choices, i)
        effects = terms(pred, clean, run.MASKS.astype(bool), target)
        np.testing.assert_array_equal(effects[[2, 5], 0], 0)
        results.append(np.einsum("ci,ait->cat", w, effects, optimize=True))
    values = np.stack(results, axis=2).reshape(2, len(KEYS), 3, 128, 64)
    rows = {}
    for k, a in zip(("mixture", "equal"), values, strict=True):
        before = prev["cases"][k]
        np.testing.assert_allclose(
            a[1].mean((1, 2)), before["panels"], rtol=0, atol=1e-12
        )
        assert abs(a[0].mean() - before["joint"]) < 1e-12
        rows[k] = {
            label: {"mean": float(v.mean()), "panels": v.mean((1, 2)).tolist()}
            for label, v in zip(KEYS, a, strict=True)
        }
    return {
        "run": 1999,
        "reference": LOCK,
        "newTargets": 0,
        "development": True,
        "privileged": True,
        "cases": rows,
        "predictionMet": all(
            min(rows["mixture"][k]["panels"]) < 0.0005
            for k in ("wrongOnly", "nearestWrong")
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
