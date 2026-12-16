"""R977. Choose eight inspections to distinguish normal operation from transient causes."""

from unittest.mock import patch

import numpy as np
import rtm_twin_selection as base
import torch

b, trial, run = base.b, base.trial, base.run
archive = base.root / "rtm-autoresearch-977-forecasts.json.gz"
original_metrics = base.metrics
NAMES = ("normal", "contrast", "value", "cause")


def metrics(joint):
    existing = original_metrics(joint)
    conditional = joint.sum(-1)
    reply = conditional.sum(-2)
    stable = conditional[..., 0, :]
    mean = stable.sum(-1, keepdims=True)
    residual = (stable - mean * reply) ** 2
    gain = np.divide(residual, reply, out=np.zeros_like(reply), where=reply > 0).sum(-1)
    assert np.isfinite(gain).all() and gain.min() >= 0 and gain.max() <= 0.25 + 1e-12
    return {k: gain if k == "normal" else existing[k] for k in NAMES}


def prices(values):
    n, m = values.shape
    assert n == 128 and m == 32
    future = np.full((m + 1, 9), -np.inf)
    future[:, 0] = 0
    price = np.zeros((m, 9))
    for j in reversed(range(m)):
        for k in range(1, min(m - j, 8) + 1):
            wait, take = future[j + 1, k], future[j + 1, k - 1]
            future[j, k] = np.maximum(wait, take + values[:, j]).mean()
            if k < m - j:
                price[j, k] = wait - take
    np.testing.assert_allclose(price[:, :3], base_price(values), rtol=0, atol=1e-12)
    assert price.min() >= -1e-12 and np.isfinite(price).all()
    return price


base_price = base.price


def trace(initial, rows, read, policy, price, schedule):
    model = base.state(initial)
    steps, answers, p = [], [], []
    n = 0
    for i, row in enumerate(rows):
        reply = None
        if row[3] is not None:
            left = 8 - len(steps)
            take = i in schedule
            if policy != "original":
                take = left > 0 and (
                    left == 32 - n
                    or metrics(base.budget.joint(model, row))[policy] >= price[n][left]
                )
            if take:
                reply = read(i)
                steps.append(i)
                answers.append(reply)
            n += 1
        p.append(base.budget.update(model, row, reply))
    assert len(steps) == 8 and len(p) == 64 and n == 32
    return {"steps": steps, "replies": answers, "p": p}


def prepare():
    assert not archive.exists()
    with patch.object(base, "metrics", metrics), patch.object(base, "price", prices):
        fitted = base.fit()
    doc, key = run.published()
    extra = b.fresh.read(base.opportunity.raw)
    assert extra["source"] == key and extra["run"] == 945
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    groups = []
    for i, v in enumerate(run.versions):
        entry = doc["entries"][str(v)]
        _, steps, replies = base.opportunity.expand(v, entry, extra["replies"][str(v)])
        group = []
        with base.twins.active(v):
            for j, (initial, rows, ledger) in enumerate(
                base.initial_states(weights, entry, i, entry["matched"], 1)
            ):
                lookup = dict(zip(steps[j].tolist(), replies[j].tolist(), strict=True))
                assert all(lookup[k] == a for k, a in ledger.items())
                policies = {
                    k: trace(
                        initial,
                        rows,
                        lookup.__getitem__,
                        k,
                        fitted["prices"].get(k),
                        ledger,
                    )
                    for k in ("original", *NAMES)
                }
                reference = entry["cells"][j]
                assert policies["original"]["steps"] == reference["steps"]
                np.testing.assert_allclose(
                    policies["original"]["p"], reference["all"], rtol=0, atol=1e-10
                )
                group.append(policies)
        assert len(group) == 16
        groups.append(group)
        print(v, flush=True)
    result = {
        "run": 977,
        "source": key,
        "extra": trial.digest(extra),
        "prices": fitted["prices"],
        "training": fitted["source"],
        "sets": groups,
    }
    b.fresh.write(archive, result)
    print(trial.digest(result), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare()
