"""R2157. Compare correction and trusted confirmation under locked stopping times."""

import json
import sys

import numpy as np
import rtm_carry_online_current_verified as trial
import torch

score = trial.score
review = score.review


def after(delta, active, draws):
    """Resample histories jointly, preserving path weights in each ratio."""
    weight = active * review.select.WEIGHT[None, :, None]
    num = (weight * delta).sum((1, 2))
    den = weight.sum((1, 2))
    totals = draws @ den
    assert totals.min() > 0
    return {
        "requestsWeighted": float(den.sum()),
        "histories": int((den > 0).sum()),
        "mean": float(num.sum() / den.sum()),
        "bounds": np.quantile((draws @ num) / totals, [0.025, 0.975]).tolist(),
    }


def report(lock):
    assert trial.model.sha(trial.PATH) == lock
    data = trial.decisions()
    with np.load(trial.PATH) as f:
        assert str(f["source"]) == trial.DECISIONS
        pred, errors = f["forecast"], f["errors"]
    assert errors.shape == (216,) and errors.max() < 1e-9
    names = trial.run.NAMES
    assert pred.shape == (2, len(names), 384, 9, 64)
    raw, masks = review.previous.risks(pred.reshape(-1, 384, 9, 64))
    raw = raw.reshape(2, len(names), 3, 128, 64)
    net = review.paid(raw, data["start"])
    draws = review.paired.draws()
    decisions = data["choices"][0]
    due = data["start"][0, ..., None] + 2
    active = (decisions >= 0)[..., None] & (np.arange(64) >= due)
    wrong = ((data["flips"] >> decisions.clip(min=0)) & 1).astype(bool)[..., None]
    y = review.previous.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    delta = (pred[0, 0] - y) ** 2 - (pred[1, 0] - y) ** 2
    assert not delta[~active].any()
    np.testing.assert_array_equal(
        pred[0, 0], np.where(active & wrong, pred[0, 0], pred[0, -1])
    )
    effect = review.previous.contrast(raw[0, 0] - raw[1, 0], draws, masks)
    effect["confirmed"] = after(delta, active & ~wrong, draws)
    effect["corrected"] = after(delta, active & wrong, draws)
    np.testing.assert_allclose(
        sum(
            effect[k]["mean"] * effect[k]["requestsWeighted"]
            for k in ("confirmed", "corrected")
        ),
        delta.shape[0] * 64 * effect["all"]["mean"],
        rtol=0,
        atol=1e-11,
    )
    primary = {}
    for j, k in enumerate(names[1:], 1):
        row = review.previous.contrast(raw[1, j] - raw[1, 0], draws, masks)
        row["net"] = review.paired.estimate(net[1, j] - net[1, 0], draws, masks["all"])
        primary[k] = row
    changed = 1 - review.frequencies(data, names)["relationOff"]["agreement"]
    gates = score.gates(primary, changed)
    return {
        "run": 2157,
        "source": lock,
        "decisions": trial.DECISIONS,
        "names": list(names),
        "versions": ["replace", "condition"],
        "price": review.PRICE,
        "draws": len(draws),
        "auditMax": float(errors.max()),
        "auditPaths": len(errors),
        "brier": raw.mean((2, 3, 4)).tolist(),
        "costAdjusted": net.mean((2, 3, 4)).tolist(),
        "conditioning": effect,
        "conditioningPass": all(
            effect[k]["bounds"][0] > 0 for k in ("all", "confirmed")
        ),
        "primary": primary,
        "changed": changed,
        "gates": gates,
        "pass": all(gates.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
