"""R1604. Separate training-order variation and uncertainty across histories."""

import numpy as np
import rtm_carry_order as study
import torch

LOCK = "a51d531c5f74c408977c73700da9329517d516d52b83ed8d718e5c758f9e639f"
score, b = study.trial.score, study.trial.b


def summary(diff, mask, draws):
    assert diff.shape == (16, *mask.shape)
    values = diff[:, mask].mean(1)
    paired = score.paired.estimate(diff.mean(0), draws, mask)
    assert abs(paired["mean"] - values.mean()) < 1e-12
    return {
        "positive": int((values > 0).sum()),
        "negative": int((values < 0).sum()),
        "range": [float(values.min()), float(values.max())],
        "orders": values.tolist(),
        "paired": paired,
    }


def report():
    assert b.decoder.sha256_file(study.PATH) == LOCK
    with np.load(study.PATH, allow_pickle=False) as data:
        assert data["names"].tolist() == ["weighted", "detection", "uniform"]
        assert (
            str(data["inputs"]) == study.study.timing.TRAIN
            and str(data["blocks"]) == study.train.BLOCKS
        )
        np.testing.assert_array_equal(data["orders"], study.orders())
        p = data["predictions"]
    _, _, _, y, phase, _ = score.direct.load()
    assert p.shape == (16, 3, *y.shape) and 0 <= p.min() <= p.max() <= 1
    loss = (p - y) ** 2
    best, values, _ = score.reference()
    off = (values[..., 0] - y) ** 2
    masks = {
        "all": np.ones_like(y, dtype=bool),
        "stable": phase == 0,
        "change": phase == 1,
        "fault": phase == 2,
        "returned": phase >= 3,
    }
    draws = score.paired.draws()
    comparisons = {}
    for k, base in (
        ("detection", loss[:, 1]),
        ("uniform", loss[:, 2]),
        ("removed", off),
    ):
        diff = base - loss[:, 0]
        comparisons[k] = {s: summary(diff, mask, draws) for s, mask in masks.items()}
    met = {k: comparisons[k]["all"]["positive"] >= 12 for k in ("detection", "uniform")}
    met["fault"] = comparisons["detection"]["fault"]["negative"] >= 12
    return {
        "run": 1604,
        "forecasts": LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "met": met,
        "comparisons": comparisons,
        "panelGainVsBest": (best - loss[:, 0].mean((-1, -2))).tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
