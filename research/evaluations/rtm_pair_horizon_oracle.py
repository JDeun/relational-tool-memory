"""R899. Distinguish the ceiling for selecting an experience from that for timing its use."""

import json
from itertools import combinations

import numpy as np
import rtm_pair_trust_wait as wait
import torch

trial, b = wait.trial, wait.b


def best(worth):
    assert worth.shape == (128,)
    w = np.zeros((16, 8))
    for i, block in enumerate(worth.reshape(16, 8)):
        ids = np.argsort(-block, kind="stable")[:2]
        w[i, ids] = 1
        maximum = max(block[j] + block[k] for j, k in combinations(range(8), 2))
        np.testing.assert_allclose(maximum, block[ids].sum(), atol=1e-12, rtol=0)
    return w.ravel()


def assess(x, t, y, novel, previous, ceiling):
    _, off, on, p = trial.choice.decode(x)
    base = (p - y) ** 2
    gain = base - (np.where(t[:, None], on, off) - y) ** 2
    tails = np.cumsum(gain[:, ::-1], axis=-1)[:, ::-1]
    times = tails.argmax(-1)
    early = best(tails[:, 0])
    free = best(tails.max(-1))

    def loss(weights, when):
        active = weights[:, None] * (np.arange(8) >= when[:, None])
        return base - active * gain

    zero = np.zeros_like(times)
    initial = loss(early, zero)
    later = loss(early, times)
    optimal = loss(free, times)
    assert initial.mean() + 1e-12 >= later.mean() and later.mean() + 1e-12 >= optimal.mean()
    np.testing.assert_allclose(optimal.mean(), ceiling, atol=1e-12, rtol=0)
    fixed = {}
    for key, score in trial.choice.scores(x[:, 0], {}).items():
        if key == "uniform":
            continue
        weight = trial.choice.selection.allocate(score.reshape(4, 32)).ravel()
        immediate, deferred = loss(weight, zero), loss(weight, times)
        np.testing.assert_allclose(immediate.mean(), previous[key], atol=1e-12, rtol=0)
        improvement = float((immediate - deferred).mean())
        fixed[key] = {
            "best": float(deferred.mean()),
            "gain": improvement,
            "novel": float((immediate - deferred)[novel].mean()),
            "below": improvement < 0.0005,
        }
    return {
        "fixed": fixed,
        "immediate": float(initial.mean()),
        "sameSelection": float(later.mean()),
        "both": float(optimal.mean()),
        "timingGain": float((initial - later).mean()),
        "reselectGain": float((later - optimal).mean()),
        "totalGain": float((initial - optimal).mean()),
        "novelGain": float((initial - optimal)[novel].mean()),
        "differentSelections": int((early * (1 - free)).sum()),
        "optimalTimes": np.bincount(times[free > 0], minlength=8).tolist(),
    }


def report():
    x, t, y, novel, _ = wait.history()
    refs = json.loads((trial.ROOT / "rtm-autoresearch-892-wait.json").read_bytes())["panels"]
    upper = json.loads((trial.ROOT / "rtm-autoresearch-893-ceiling.json").read_bytes())["panels"]
    rows = {
        k: assess(x[i], t[i], y[i], novel[i], refs[k]["brier"], upper[k]["bestFree"])
        for i, k in enumerate(wait.error.names)
    }
    return {
        "run": 899,
        "newTargets": 0,
        "heldTargets": 3072,
        "usesHeldLabels": True,
        "panels": rows,
        "closeTimingOnly": {k: any(v["fixed"][k]["below"] for v in rows.values()) for k in rows["827"]["fixed"]},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
