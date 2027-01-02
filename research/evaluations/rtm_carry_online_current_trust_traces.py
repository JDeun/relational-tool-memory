"""R2481–2484. Fit lagged discrepancy traces without consuming any held labels."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_sensitivity as study
import torch

train = study.train
PATH = train.PATH.with_name("rtm-autoresearch-2484-traces.json")


def traces(d, keep):
    signed = np.zeros_like(d)
    magnitude = np.zeros_like(d)
    if keep:
        for t in range(1, d.shape[-1]):
            signed[..., t] = 0.75 * signed[..., t - 1] + 0.25 * d[..., t - 1]
            magnitude[..., t] = 0.75 * magnitude[..., t - 1] + 0.25 * abs(d[..., t - 1])
    product = d * signed
    return np.stack(
        [d, signed, magnitude, product, abs(d) - magnitude, product < 0], -1
    )


def features(x, d, keep):
    assert d.shape == x.shape[:-1] and x.shape[-1] == 8
    return np.concatenate([x, traces(d, keep)], axis=-1)


def fit(batch):
    b, full, y, when, wrong = batch
    x, f, _ = train.features(b, full, when, np.arange(4), wrong)
    assert x.shape == (128, 9, 4, 64, 8)
    w = np.sqrt(train.W)[None, :, None, None]
    d = f - b
    assert train.model.sha(train.parent.fit.PATH) == train.PAIRS
    with np.load(train.parent.fit.PATH) as source:
        scores = source["train_scores"]
        assert tuple(source["names"]) == train.READ
    policies = {}
    for keep in (True, False):
        full_x = features(x, d, keep)
        for key, raw in zip(train.READ, scores, strict=True):
            a = train.design(full_x, raw, True)
            theta = train.solve(a, d * w, (y - f) * w)
            assert len(theta) == 28
            if key == "relationOff":
                assert not theta[14:].any()
            if not keep:
                assert not theta.reshape(2, 14)[:, [9, 10, 11, 13]].any()
            policies[("trace_" if keep else "reset_") + key] = theta.tolist()
    return {
        "run": 2484,
        "source": train.old.SOURCE,
        "pairs": train.PAIRS,
        "weights": policies,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = fit(train.paths())
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
