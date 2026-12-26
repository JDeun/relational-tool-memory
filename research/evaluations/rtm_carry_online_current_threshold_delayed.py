"""R2180. Freeze the training optimum and a randomized equal-rate threshold policy."""

import json
import sys

import numpy as np
import rtm_carry_online_current_threshold as train
import torch

trial = train.anchor.reward.trial
model = trial.model
REFERENCE = "191e13f8a9c872f3a6859cf48cc88ce925152c2db6ab7a36458a2ee0ed7a19de"
ANCHOR = trial.PATH.with_name("rtm-autoresearch-2162-anchor-forecast.npz")
OPT = ANCHOR.with_name("rtm-autoresearch-2179-threshold.json")
PATH = ANCHOR.with_name("rtm-autoresearch-2180-thresholds.npz")


def match(x, target):
    # The probability of ever crossing a cut depends only on the maximum.
    cuts = np.unique(np.r_[x.ravel(), train.SKIP])
    masses = np.broadcast_to(train.WEIGHT, x.shape[:2]) / len(x)
    maxima = np.searchsorted(cuts, x.max(-1))
    hist = np.bincount(maxima.ravel(), weights=masses.ravel(), minlength=len(cuts))
    rates = hist[::-1].cumsum()[::-1]
    assert 0 < target < rates[0]
    high = int(np.flatnonzero(rates < target)[0])
    lo = high - 1
    alpha = (target - rates[high]) / (rates[lo] - rates[high])
    assert 0 <= alpha <= 1
    return cuts[[lo, high]], float(alpha)


def policies(lock):
    assert model.sha(OPT) == lock and model.sha(ANCHOR) == REFERENCE
    opt = json.loads(OPT.read_text())
    _, x, _, _ = train.anchor.load(opt["source"])
    error = x.numpy()[..., 0, 5]
    with np.load(ANCHOR) as f:
        steps, flips = f["steps"], f["flips"]
        target = float(((f["choices"][0] >= 0) @ train.WEIGHT).mean())
    thresholds, alpha = match(error, target)
    cuts = np.r_[opt["threshold"], thresholds]
    choices = train.choose(error, cuts)
    calls = ((choices >= 0) @ train.WEIGHT).mean(1)
    np.testing.assert_allclose(
        alpha * calls[1] + (1 - alpha) * calls[2], target, atol=1e-12, rtol=0
    )
    start = np.where(choices >= 0, steps[np.arange(len(steps))[:, None], choices], 64)
    return {
        "steps": steps,
        "flips": flips,
        "choices": choices,
        "start": start,
        "calls": calls,
        "alpha": np.array(alpha),
        "cuts": cuts,
        "target": np.array(target),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = policies(sys.argv[1])
    result = trial.replay(data, sys.argv[1])
    model.save(PATH, {**data, **result, "forecast": result["forecast"][1]})
