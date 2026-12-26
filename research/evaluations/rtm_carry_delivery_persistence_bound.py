"""R1993. Bound any choice or interpolation between the two R1992 forecasts."""

import json

import numpy as np
import rtm_carry_delivery_persistence_score as score
import torch

policy = score.policy
sha = score.sha


def parts(joint, middle, hard, y):
    assert np.isin(y, [0, 1]).all()
    assert ((hard == joint) | (hard == middle)).all()
    assert min(joint.min(), middle.min()) >= 0 and max(joint.max(), middle.max()) <= 1
    base = (joint - y) ** 2
    alt = (middle - y) ** 2
    best = np.minimum(base, alt)
    projected = np.clip(y, np.minimum(joint, middle), np.maximum(joint, middle))
    np.testing.assert_allclose(best, (projected - y) ** 2, rtol=0, atol=1e-15)
    missed = np.where(hard == joint, base - best, 0)
    spared = np.where(hard == middle, alt - best, 0)
    hard_gain = base - (hard - y) ** 2
    np.testing.assert_allclose(
        hard_gain, base - best - missed - spared, rtol=0, atol=1e-15
    )
    return np.stack([base - best, missed, spared, hard_gain])


def report():
    path = policy.PATH.with_name("rtm-autoresearch-1992-persistence-gate.json")
    assert (
        sha(path) == "69f157085f1a9d1005967c0d9045fcb8b771a7a8aca81cab9c7b5efdd886dea2"
    )
    ref = json.loads(path.read_text())
    assert sha(policy.PATH) == ref["source"]
    doc, base, p, mid, choices, prob = policy.prepare()
    policy.verify(doc)
    _, _, _, y, _, _ = score.trial.prior.prev.source.direct.load()
    q = score.trial.scenarios()
    weights = np.stack([q[-1], q[[4, 5]].mean(0)])
    results = []
    for i, t in enumerate(y.reshape(-1, 64)):
        pred, *_ = policy.forecast(base, p, mid, choices, prob, i)
        results.append(
            np.einsum("ci,ait->cat", weights, parts(*pred[:3], t), optimize=True)
        )
    values = np.stack(results, axis=2).reshape(2, 4, 3, 128, 64)
    rows = {}
    for k, v in zip(("mixture", "equal"), values, strict=True):
        np.testing.assert_allclose(
            v[-1].sum((1, 2)),
            ref["cases"][k]["gain"]["hard"]["joint"]["panelSums"],
            rtol=0,
            atol=1e-11,
        )
        rows[k] = {
            name: {"all": float(a.mean()), "panels": a.mean((1, 2)).tolist()}
            for name, a in zip(
                ("upper", "missedBenefit", "avoidedHarm", "hardGain"), v, strict=True
            )
        }
    return {
        "run": 1993,
        "development": True,
        "newTargets": 0,
        "source": sha(path),
        "cases": rows,
        "predictionMet": all(min(v["upper"]["panels"]) < 0.0005 for v in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False, indent=2))
