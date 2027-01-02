"""R1897. Hindsight limits for switching among three fixed evidence readings."""

import json
import sys

import numpy as np
import rtm_carry_probe_context_score as trial
import torch


def mixture(loss):
    return 0.9 * loss[..., 0, :] + 0.1 * loss[..., 1, :]


def bounds(p, y):
    assert p.shape == (3, 2, len(y)) and np.isin(y, [0, 1]).all()
    assert 0 <= p.min() <= p.max() <= 1
    loss = (p - y) ** 2
    joint = mixture(loss)
    shared = joint.min(0)
    free = mixture(loss.min(0))
    # For y=0 select the lowest forecast, and for y=1 the highest.
    arbitrary = mixture(
        np.maximum(p[0] ** 2 - p.min(0) ** 2, (1 - p[0]) ** 2 - (1 - p.max(0)) ** 2)
    )
    assert (free <= shared + 1e-13).all() and (shared <= joint[0] + 1e-13).all()
    assert (joint[0] - free <= arbitrary + 1e-13).all()
    return joint, shared, free, arbitrary


def report(lock):
    predictions, later = trial.load(lock)
    result = evaluate(predictions, later, "context_", "context_direct")
    return {
        "run": 1897,
        "source": lock,
        **result,
        "predictionMet": max(result["gains"]["context_internal"]["free"]["panels"])
        < 0.0005,
    }


def evaluate(predictions, later, prefix, direct):
    _, _, matched, y, phase, novel = trial.score.prev.direct.load()
    masks = trial.score.groups(later, matched, phase, novel)
    names = tuple(prefix + k for k in ("internal", "exchanged", "neutral"))
    p = np.stack([predictions[k][:, later] for k in names])
    joint, shared, free, arbitrary = bounds(p, y[later])

    def stats(values):
        panel = np.zeros_like(y, dtype=float)
        panel[later] = values
        return {
            "panels": (panel.sum((1, 2)) / later.sum((1, 2))).tolist(),
            **{k: float(panel[v].mean()) for k, v in masks.items()},
        }

    gains = {}
    for name in (
        names[0],
        "update",
        direct,
        prefix + "mixed",
        "fixed",
    ):
        risk = mixture((predictions[name][:, later] - y[later]) ** 2)
        gains[name] = {"shared": stats(risk - shared), "free": stats(risk - free)}
    counts = {}
    for k, loss in zip(names[1:], joint[1:], strict=True):
        d = loss - joint[0]
        counts[k] = {
            "improved": int((d < -1e-12).sum()),
            "worsened": int((d > 1e-12).sum()),
            "tied": int((abs(d) <= 1e-12).sum()),
        }
    return {
        "development": True,
        "newTargets": 0,
        "hindsight": True,
        "gains": gains,
        "arbitraryLabels": stats(arbitrary),
        "counts": counts,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
