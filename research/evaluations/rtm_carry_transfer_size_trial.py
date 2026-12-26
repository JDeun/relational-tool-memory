"""R2051. Paired development checks for 0.8B writes transferred to 2B."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_collapse_trial as reference
import rtm_carry_delivery_reliability_residual_trial as baseline
import rtm_carry_transfer_size_frozen as frozen
import torch

model = frozen.model
size = frozen.size
trial = baseline.trial
reuse = baseline.reuse
NAMES = (
    "internal2B",
    "relationOff",
    "distilled2B",
    "distilled08",
    "internal08",
    *model.KINDS[1:-1],
    "ridge",
    "keep",
)
SMALL = "8e048b42a39f8f895b1ee8529ff23c6690587264611fc3b82eb248b0358d6112"


def forecasts(lock):
    assert trial.sha(frozen.PATH) == lock
    _, d = size.params()
    batch, held, _, weight, _ = model.inputs()
    x = batch[0][batch[-1]]
    mass = weight[None, :, None].expand_as(batch[-1])[batch[-1]]
    u, state, keep, valid = held
    with np.load(frozen.PATH, allow_pickle=False) as f:
        assert str(f["weights"]) == size.LOCK and str(f["source"]) == model.LOCK
        assert str(f["revision"]) == size.REVISION and float(f["divisor"]) == d
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert float(f["scale"]) > 0 and not f["relationOff"].any()
        teacher = f["teacher"]
        assert teacher.shape == (len(x),) and np.isfinite(teacher).all()
        coef, rank, _ = reference.fit.distill(x.numpy(), teacher, mass.numpy())
        scores = torch.zeros((3, *keep.shape), dtype=keep.dtype)
        for j, k in enumerate(("internal", "relationOff")):
            v = torch.from_numpy(f[k])
            assert v.shape == keep[valid].shape
            scores[j, valid] = v
        scores[2, valid] = reference.fit.bilinear(u[valid], torch.from_numpy(coef))
    pred = baseline.direct.project(state, scores, keep).numpy()
    np.testing.assert_array_equal(pred[1], keep.numpy())
    assert scores.isfinite().all() and scores[0].abs().max() > 0
    small = reference.restore(SMALL)
    with np.load(size.WEIGHTS, allow_pickle=False) as f:
        old = f["forecast"]
        np.testing.assert_array_equal(old[0], small[2])
        np.testing.assert_array_equal(old[-1], pred[1])
        assert tuple(f["names"]) == model.KINDS
    assert trial.sha(baseline.direct.PATH) == baseline.RIDGE
    with np.load(baseline.direct.PATH, allow_pickle=False) as f:
        ridge = f["forecast"]
    p = np.concatenate([pred, small[1:2], old[:-1], ridge[None], keep.numpy()[None]])
    assert (
        p.shape == (len(NAMES), 384, 9, 64)
        and -1e-12 <= p.min() <= p.max() <= 1 + 1e-12
    )
    audit, left, right, *_ = reuse.inputs()
    audit["max"]["transfer"] = reuse.discrepancy(
        np.moveaxis(p, 0, -1), left, right, 1e-10
    )
    return p, coef, int(rank), audit


def grade(p):
    y, masks = trial.trial.evidence()
    draws = trial.prior.paired.draws()
    risk = (p - y) ** 2
    mix = trial.trial.average(risk, reuse.W)
    raw = trial.trial.average(risk, trial.prior.WEIGHTS["original"])
    distance = trial.trial.average(abs(p - p[0]), reuse.W)
    panels = []
    with patch.object(trial.prior, "NAMES", NAMES):
        for i in range(3):
            sample = draws[:, 128 * i : 128 * (i + 1)]
            r = trial.prior.grade(
                mix[:, i], raw[:, i], {k: m[i] for k, m in masks.items()}, sample
            )
            assert r["gains"]["relationOff"] == r["gains"]["keep"]
            sub = reference.row(
                mix[2, i] - mix[0, i], distance[2, i], distance[-1, i], sample
            )
            sub["both"] = sub["equivalent"] and sub["relative"] < 0.1
            r["substitution"] = sub
            panels.append(r)
    brier = dict(zip(NAMES, mix.mean((1, 2, 3)).tolist(), strict=True))
    passed = all(r["pass"] for r in panels)
    close = all(r["substitution"]["equivalent"] for r in panels)
    return {
        "panels": panels,
        "pass": passed,
        "brier": brier,
        "predictionMet": not passed and close,
    }


def report(lock):
    p, c, rank, audit = forecasts(lock)
    return {
        "run": 2051,
        "development": True,
        "newTargets": 0,
        "source": lock,
        "audit": audit,
        "rank": rank,
        "coefficients": c.tolist(),
        **grade(p),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
