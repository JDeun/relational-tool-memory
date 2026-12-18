"""R2024. Can any router over the fixed first-use and current decisions pass?"""

import json
import sys

import numpy as np
import rtm_carry_delivery_reliability_range as ranges
import rtm_carry_delivery_reliability_reuse as reuse
import torch


def ceiling(pred, signal, keep, state, y):
    assert len(pred) == len(signal) == 3 and pred.shape == signal.shape
    z, a, b = np.moveaxis(state, -1, 0)
    assert np.isin(y, [0, 1]).all()
    assert np.all((pred >= -1e-12) & (pred <= 1 + 1e-12))
    np.testing.assert_allclose(
        pred, keep + ranges.change(z, np.tanh(signal)) * (b - a), rtol=0, atol=3e-14
    )

    def benefit(p):
        return (keep - y) ** 2 - (p - y) ** 2

    aligned = np.sign((y - 0.5) * (b - a))
    direction = keep + ranges.change(z, aligned) * (b - a)
    full = benefit(direction)
    hard = np.where((np.sign(signal) == aligned).any(0), full, 0.0)
    soft = benefit(pred).max(0).clip(min=0.0)
    assert (soft <= hard + 1e-12).all() and (hard <= full + 1e-12).all()
    return soft, hard, full


def report(lock):
    _, _, _, p, s, keep, state = reuse.restore(lock)
    y, _ = reuse.trial.trial.evidence()
    ref = reuse.source.PATH.with_name("rtm-autoresearch-2013-reliability-bound.json")
    baseline = json.loads(ref.read_text())["cases"]["mixture"]["1"]["panels"]
    rows = {}
    for j, name in enumerate(reuse.NAMES):
        gains = ceiling(p[:, j], s[:, j], keep, state, y)
        means = reuse.trial.trial.average(np.stack(gains), reuse.W).mean((2, 3))
        np.testing.assert_allclose(means[2], baseline, atol=1e-12, rtol=0)
        rows[name] = {
            k: v.tolist()
            for k, v in zip(("mixture", "direction", "free"), means, strict=True)
        }
    return {
        "run": 2024,
        "development": True,
        "source": lock,
        "oracle": True,
        "newTargets": 0,
        "rows": rows,
        "predictionMet": min(rows["internal"]["mixture"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
