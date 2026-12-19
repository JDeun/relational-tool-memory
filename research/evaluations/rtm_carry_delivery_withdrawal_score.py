"""R1995. Bound per-request withdrawal with one protected, verified record."""

import json

import numpy as np
import rtm_carry_delivery_withdrawal as policy
import torch

study = policy.study
trial = study.study.trial
sha = study.study.tree.sha
LOCK = "e2b0e9233b47d2225a000945d76896b912c87af3309d1c169515381195ce8cd0"


def report():
    ref = policy.PATH.with_name("rtm-autoresearch-1992-persistence-gate.json")
    assert (
        sha(ref) == "69f157085f1a9d1005967c0d9045fcb8b771a7a8aca81cab9c7b5efdd886dea2"
    )
    assert sha(policy.PATH) == LOCK
    prev = json.loads(ref.read_text())
    record, base, p, den, choices = policy.prepare()
    policy.verify(record)
    _, _, _, y, _, _ = trial.prior.prev.source.direct.load()
    q = trial.scenarios()
    w = np.stack([q[-1], q[[4, 5]].mean(0)])
    results = []
    for i, t in enumerate(y.reshape(-1, 64)):
        assert np.isin(t, [0, 1]).all()
        pred = policy.forecasts(base, p, den, choices, i)
        losses = (pred - t) ** 2
        gain = losses[0] - losses.min(0)
        assert gain.min() >= 0
        terms = np.stack([losses[0], gain, gain > 1e-12])
        results.append(np.einsum("ci,ait->cat", w, terms, optimize=True))
    values = np.stack(results, axis=2).reshape(2, 3, 3, 128, 64)
    rows = {}
    for name, (baseline, gain, changed) in zip(
        ("mixture", "equal"), values, strict=True
    ):
        assert abs(baseline.mean() - prev["cases"][name]["brier"]["joint"]) < 1e-12
        rows[name] = {
            "joint": float(baseline.mean()),
            "upper": float(gain.mean()),
            "panels": gain.mean((1, 2)).tolist(),
            "positiveShare": float(changed.mean()),
        }
    return {
        "run": 1995,
        "source": LOCK,
        "development": True,
        "newTargets": 0,
        "usesAnswers": True,
        "cases": rows,
        "predictionMet": min(rows["mixture"]["panels"]) > 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
