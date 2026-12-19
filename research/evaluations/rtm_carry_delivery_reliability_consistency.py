"""R2019. How often must a posterior adjustment be allowed to change direction?"""

import json
import sys

import numpy as np
import rtm_carry_delivery_reliability_teacher_trial as study
import torch

source = study.source


def grouped(ids, gains):
    # Rows are actions from -1 to +1. The middle row means no action.
    assert gains.shape[1:] == ids.shape and np.all(gains[len(gains) // 2] == 0)

    def sums(values):
        return np.bincount(ids, weights=values)

    shared = np.maximum.reduce([sums(v) for v in gains])
    directions = np.maximum(sums(gains[0].clip(min=0)), sums(gains[-1].clip(min=0)))
    assert np.all(shared <= directions + 1e-12)
    return float(shared.sum()), float(directions.sum())


def panel(slot, state, keep, paths, y, steps, w):
    assert np.all(np.diff(steps.astype(int), axis=1) > 0)
    i, j, t = np.where(slot > 0)
    record = slot[i, j, t].astype(int)
    count = (steps[i] <= t[:, None]).sum(1)
    assert np.all(record <= count)
    ids = (i * len(w) + j) * 9 + record
    bit = study.teacher.status(slot, paths)[i, j, t]
    z, a, b = state[i, j, t].T
    residual = y[i, 0, t] - keep[i, j, t]

    def gain(s):
        d = (b - a) * study.calc.change(z, s)
        return (2 * residual - d) * d * w[j] / (len(slot) * slot.shape[-1])

    gains = np.stack([gain(s) for s in np.linspace(-1.0, 1.0, 33)])
    free = np.maximum(gains[0], gains[-1])
    assert (free >= -1e-14).all() and (gains <= free + 1e-14).all()
    correct = gain(2.0 * bit - 1).clip(min=0).sum()
    fixed, direction = grouped(ids, gains)
    grid, refresh = grouped(ids * 9 + count, gains)
    assert (
        correct <= direction + 1e-12
        and direction <= refresh + 1e-12
        and refresh <= free.sum() + 1e-12
    )
    assert fixed <= grid + 1e-12
    return {
        "correctDirection": float(correct),
        "fixedGrid": fixed,
        "fixedDirection": direction,
        "checkGrid": grid,
        "checkDirection": refresh,
        "free": float(free.sum()),
    }


def report(lock):
    assert study.trial.sha(source.PATH) == lock == study.model.LOCK
    with np.load(source.PATH, allow_pickle=False) as f:
        slot, state, keep = (f["test_" + k] for k in ("slot", "state", "keep"))
    y, _ = study.trial.trial.evidence()
    paths = source.data.sample(384, 199602)
    with np.load(source.data.run.PATH, allow_pickle=False) as f:
        steps = f["steps"]
    rows = []
    for j in range(3):
        s = slice(j * 128, j * 128 + 128)
        rows.append(
            panel(slot[s], state[s], keep[s], paths[s], y[s], steps[s], study.MIX)
        )
    ref = source.PATH.with_name("rtm-autoresearch-2013-reliability-bound.json")
    expected = json.loads(ref.read_text())["cases"]["mixture"]["1"]["panels"]
    np.testing.assert_allclose([r["free"] for r in rows], expected, atol=1e-12, rtol=0)
    return {
        "run": 2019,
        "development": True,
        "source": lock,
        "newTargets": 0,
        "oracle": True,
        "panels": rows,
        "predictionMet": min(r["correctDirection"] for r in rows) < 0.0005
        and all(r["fixedDirection"] < r["free"] for r in rows),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
