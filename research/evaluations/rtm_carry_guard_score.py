"""R1606. Measure finite-step movement and held-history effects separately."""

import numpy as np
import rtm_carry_guard as study
import torch

LOCK = "5d9345e134759b3a456faf193c4b3b96609d2d1433fa013d87b37f9f5f90a70e"
trial = study.order.trial


def movement(stats):
    _, n, flag, before, after, dot, rounded = stats.reshape(-1, 7).T
    used = n > 0
    shifted = flag > 0
    assert np.array_equal(shifted, dot > 0) and not shifted[~used].any()
    return {
        "extraGradients": int(used.sum()),
        "projected": int(shifted.sum()),
        "increase": int((after > before).sum()),
        "projectedIncrease": int(((after > before) & shifted).sum()),
        "meanProtectedChange": float((after - before)[used].mean()),
        "maxDirectionalAfterRounding": float(rounded.max()),
    }


def report():
    assert study.b.decoder.sha256_file(study.PATH) == LOCK
    assert study.b.decoder.sha256_file(study.order.PATH) == study.parent.LOCK
    with (
        np.load(study.PATH, allow_pickle=False) as data,
        np.load(study.order.PATH, allow_pickle=False) as prior,
    ):
        assert (
            str(data["parent"]) == study.parent.LOCK
            and tuple(data["names"]) == study.NAMES
        )
        np.testing.assert_array_equal(data["orders"], prior["orders"])
        np.testing.assert_array_equal(
            data["masks"].sum((-1, -2)), data["steps"][..., 1]
        )
        steps = data["steps"]
        p, old = data["predictions"], prior["predictions"]
    _, _, _, y, phase, _ = trial.score.direct.load()
    assert p.shape == (16, 2, *y.shape) and 0 <= p.min() <= p.max() <= 1
    loss = (p[:, 0] - y) ** 2
    best, values, _ = trial.score.reference()
    masks = {
        "all": np.ones_like(y, dtype=bool),
        "stable": phase == 0,
        "active": np.isin(phase, [1, 2]),
        "change": phase == 1,
        "fault": phase == 2,
        "returned": phase >= 3,
    }
    draws = trial.score.paired.draws()
    comparisons = {}
    for k, q in (
        ("weighted", old[:, 0]),
        ("detection", old[:, 1]),
        ("random", p[:, 1]),
        ("removed", values[..., 0]),
    ):
        diff = (q - y) ** 2 - loss
        comparisons[k] = {
            s: study.parent.summary(diff, mask, draws) for s, mask in masks.items()
        }
    met = {
        "active": comparisons["weighted"]["active"]["positive"] >= 12,
        "random": comparisons["random"]["active"]["paired"]["mean"] > 0,
        "overall": comparisons["detection"]["all"]["paired"]["mean"] > 0,
    }
    return {
        "run": 1606,
        "forecasts": LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "met": met,
        "comparisons": comparisons,
        "training": {name: movement(steps[:, i]) for i, name in enumerate(study.NAMES)},
        "panelGainVsBest": (best - loss.mean((-1, -2))).tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    study.b.decoder.print_report(report())
