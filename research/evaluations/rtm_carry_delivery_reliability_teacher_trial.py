"""R2018. Grade tools and separately measure selected-report error calibration."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_range as calc
import rtm_carry_delivery_reliability_teacher as teacher
import rtm_carry_delivery_reliability_trial as trial
import torch

model = teacher.model
source = teacher.source
MIX = trial.prior.WEIGHTS["mixture"]


def calibration(prob, err, valid, w, draws, names):
    assert prob.shape == (len(names), *valid.shape) and err.shape == valid.shape
    assert (prob >= 0).all() and (prob <= 1).all()
    selected = np.einsum("hpt,p->h", valid, w)
    totals = draws @ selected
    assert (totals > 0).all()
    losses = np.einsum("khpt,p->kh", (prob - err) ** 2 * valid, w)
    result = {}
    for k, row in zip(names, losses, strict=True):
        delta = losses[-1] - row
        result[k] = {
            "brier": float(row.sum() / selected.sum()),
            "gain": float(delta.sum() / selected.sum()),
            "bounds": np.quantile((draws @ delta) / totals, [0.025, 0.975]).tolist(),
        }
    return {"weightedCount": float(selected.sum()), "methods": result}


def report(lock):
    assert trial.sha(teacher.PATH) == lock
    batch, held, *_ = model.inputs()
    with np.load(teacher.PATH, allow_pickle=False) as f:
        assert str(f["baseline"]) == teacher.BASELINE
        assert str(f["trainingTarget"]) == teacher.digest(teacher.targets(batch))
    with patch.object(model, "PATH", teacher.PATH):
        result = trial.report(lock)
        pred, scores = trial.restore(lock)
    ref, old = trial.restore(teacher.BASELINE)
    np.testing.assert_array_equal(pred[-1], ref[-1])
    y, masks = trial.trial.evidence()
    draws = trial.prior.paired.draws()
    delta = trial.trial.average(((ref[0] - y) ** 2 - (pred[0] - y) ** 2)[None], MIX)[0]
    paired = trial.prior.paired.estimate(delta, draws, masks["all"])
    with (
        np.load(source.PATH, allow_pickle=False) as f,
        np.load(model.train.source.PATH, allow_pickle=False) as d,
    ):
        slot = f["test_slot"]
        paths = d["test_paths"]
    np.testing.assert_array_equal(paths, source.data.sample(384, 199602))
    err = teacher.status(slot, paths)
    _, state, keep, valid = held
    np.testing.assert_array_equal(valid.numpy(), slot != 0)
    z, a, b = np.moveaxis(state.numpy(), -1, 0)
    signals = np.concatenate([scores, old[:1], np.zeros_like(old[:1])])
    prob = z + calc.change(z, np.tanh(signals))
    expected = np.concatenate([pred[:-1], ref[:1], keep.numpy()[None]])
    np.testing.assert_allclose(a + prob * (b - a), expected, atol=3e-12, rtol=0)
    diag = calibration(
        prob, err, slot != 0, MIX, draws, (*model.KINDS, "toolTrained", "keep")
    )
    assert diag["methods"]["relationOff"] == diag["methods"]["keep"]
    result.update(
        run=2018,
        baseline=teacher.BASELINE,
        toolGainVs2014=paired,
        calibration=diag,
        predictionMet=diag["methods"]["internal"]["gain"] > 0
        and min(p["gains"]["keep"]["mean"] for p in result["panels"]) < 0.0005,
    )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
