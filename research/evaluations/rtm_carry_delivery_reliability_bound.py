"""R2013. Development ceiling under bounds on posterior log-odds changes."""

import json
import sys

import numpy as np
import rtm_carry_delivery_reliability as model
import torch

trial = model.endpoint.trial
data = model.data


def alternatives(state, slot, paths, y, keep):
    z, a, b = np.moveaxis(state, -1, 0)
    np.testing.assert_allclose(keep, a + z * (b - a), atol=2e-12, rtol=0)
    assert np.isin(y, [0, 1]).all()
    direction = (2.0 * y - 1) * (b - a)
    # Choosing an endpoint is optimal for binary outcomes and squared loss.
    target = np.where(direction > 0, 1.0, 0.0)
    pred = {"free": a + target * (b - a)}
    for k in (1, 2, 4):
        exp = np.exp(np.where(direction > 0, k, -k))
        p = z * exp / (1 - z + z * exp)
        pred[str(k)] = a + p * (b - a)
    pred["sharpen"] = np.where((z - 0.5) * direction > 0, pred["free"], keep)
    error = (paths[..., None] >> np.maximum(slot.astype(int) - 1, 0)) & 1
    pred["trueStatus"] = np.where(error, b, a)
    for key, v in pred.items():
        pred[key] = np.where(slot == 0, keep, v)
    gain = {k: (keep - y) ** 2 - (v - y) ** 2 for k, v in pred.items()}
    for k, j in (
        ("1", "2"),
        ("2", "4"),
        ("4", "free"),
        ("trueStatus", "free"),
        ("sharpen", "free"),
    ):
        assert np.max(gain[k] - gain[j]) < 5e-12
    assert min(gain[k].min() for k in ("free", "1", "sharpen")) >= -5e-12
    return gain


def report(lock):
    assert (
        model.sha(model.PATH) == lock
        and model.sha(model.train.source.PATH) == model.train.LOCK
    )
    with np.load(model.PATH, allow_pickle=False) as f:
        assert (
            str(f["source"]) == model.train.LOCK
            and str(f["posterior"]) == model.endpoint.LOCK
        )
        slot, state, p = f["test_slot"], f["test_state"], f["test_keep"]
    with np.load(model.train.source.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["test_prob"][..., 0], p)
    paths = data.sample(384, 199602)
    y, masks = trial.evidence()
    gain = alternatives(state, slot, paths, y, p)
    draws = trial.prior.paired.draws()
    assert model.sha(trial.REFERENCE) == trial.KEY
    prev = json.loads(trial.REFERENCE.read_text())
    cases = {}
    for name in ("mixture", "equal"):
        w = trial.prior.WEIGHTS[name]
        assert (
            abs(
                trial.average(((p - y) ** 2)[None], w).mean()
                - prev["cases"][name]["brier"]["keep"]
            )
            < 1e-12
        )
        changes = trial.average(np.stack(list(gain.values())), w)
        cases[name] = {
            k: {
                "panels": v.mean((1, 2)).tolist(),
                "gain": trial.prior.paired.estimate(v, draws, masks["all"]),
            }
            for k, v in zip(gain, changes, strict=True)
        }
    mix = cases["mixture"]
    feasible = [k for k in ("1", "2", "4", "free") if min(mix[k]["panels"]) >= 0.0005]
    return {
        "run": 2013,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "cases": cases,
        "narrowest": feasible[0] if feasible else None,
        "predictionMet": min(mix["free"]["panels"]) > 0.0005
        and min(mix["trueStatus"]["panels"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
