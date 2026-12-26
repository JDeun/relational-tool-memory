"""R790. Integrate both possible source notices once per environment on paired histories."""

import argparse
from pathlib import Path

import numpy as np
import rtm_symmetric_trust as symmetric
import torch

b = symmetric.b


def update(r, p):
    return p * r / (p * r + (1 - p) * (1 - r))


def draws():
    cells = np.arange(32).reshape(2, 2, 8)
    split = np.random.default_rng(79001).integers(0, 2, (10000, 2, 2, 8))
    return cells[np.arange(2)[None, :, None, None], split, np.arange(8)].reshape(10000, 32)


def comparison(delta, novel):
    means = delta.mean(1)
    values = means[draws()].mean(1)
    low, high = np.quantile(values, [0.025, 0.975]).tolist()
    gain = float(means.mean())
    unseen = float(delta[novel].mean())
    return {"gain": gain, "interval": [low, high], "novel": unseen, "pass": gain >= 0.002 and low > 0 and unseen >= 0}


def average(loss, quality):
    # Axis 1 is the source (original first), axis 3 the notice (matching first).
    assert loss.shape[1] == loss.shape[-1] == 2
    correct = (loss[:, 0, :, 0] + loss[:, 1, :, 1]) / 2
    wrong = (loss[:, 0, :, 1] + loss[:, 1, :, 0]) / 2
    return quality * correct + (1 - quality) * wrong


def assessment(x, y, novel):
    a, c, d, r = np.moveaxis(x, -1, 0)
    np.testing.assert_allclose(d, c + r * (a - c), rtol=0, atol=1e-10)
    q = np.stack([update(r, p) for p in (0.9, 0.1)], -1)
    pred = c[..., None] + q * (a - c)[..., None]
    errors = (pred - y[:, None, :, None]) ** 2
    hard = (np.stack([a, c], -1) - y[:, None, :, None]) ** 2
    baseline = ((d - y[:, None, :]) ** 2).mean(1)
    report = {"ignoreNotice": float(baseline.mean())}
    for quality in (0.9, 0.5, 0.1):
        loss = average(errors, quality)
        follow = average(hard, quality)
        report[str(quality)] = {
            "adjusted": float(loss.mean()),
            "trustNotice": float(follow.mean()),
            "vsIgnore": comparison(baseline - loss, novel),
            "vsFollow": comparison(follow - loss, novel),
        }
    correct, wrong = [float((baseline - average(errors, q)).mean()) for q in (1.0, 0.0)]
    report["breakEven"] = -wrong / (correct - wrong) if correct > wrong and wrong <= 0 <= correct else None
    report.update(allCorrectGain=correct, allWrongGain=wrong)
    return report


def study(x, y, novel, seal):
    assert x.shape == (32, 2, 64, 4) and y.shape == (32, 64)
    table = {"source": seal}
    for period, s in (("early", slice(8)), ("later", slice(8, None))):
        table[period] = assessment(x[:, :, s], y[:, s], novel.reshape(32, 64)[:, s])
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    sources = list(symmetric.cohorts())
    results = {str(k): study(*row) for k, *row in sources}
    if args.cache:
        np.savez_compressed(
            args.cache,
            **{
                str(k) + label: v
                for k, *row in sources
                for label, v in zip(("x", "y", "novel", "seal"), row, strict=True)
            },
        )
    passed = sum(v["early"]["0.9"]["vsIgnore"]["pass"] for v in results.values())
    b.decoder.print_report({"run": 790, "newTargets": 0, "cohorts": results, "passed": passed, "advance": passed >= 2})
