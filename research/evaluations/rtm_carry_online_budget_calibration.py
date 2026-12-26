"""R3582. Learn common attenuation from five training trials, excluding evaluation rows."""

import json

import numpy as np
import rtm_carry_online_budget_direction as training
import rtm_carry_online_budget_past as past
import torch

factor = past.factor
PATH = factor.ROOT / "rtm-autoresearch-3582-calibration.json"
FAMILIES = {"observed": 4, "both": 8, "corrected": 4, "conflict": 2}


def cells(p, q, start, arrival, step, bit):
    first = start - p
    last = q - start
    conflict = (first * last < 0) & (abs(first) > 1e-12) & (abs(last) > 1e-12)
    time = np.arange(64)
    live = time >= arrival[:, None, None]
    changed = live & bit[..., None].astype(bool)
    seen = live & (time >= step[:, None, None])
    assert not np.where(live, 0, q - p).any() and not np.where(live, 0, first).any()
    assert np.isin(bit, [0, 1]).all()
    return {
        "observed": 2 * seen + (~conflict),
        "both": 4 * changed + 2 * seen + (~conflict),
        "corrected": 2 * changed + (~conflict),
        "conflict": (~conflict).astype(int),
    }


def fit():
    assert factor.seal.sha(training.data.PATH) == training.LOCK
    with np.load(training.data.PATH) as f:
        assert (
            tuple(f["runs"][:5]) == past.RUNS and training.data.POLICIES[0] == "error"
        )
        d = {
            k: f[k][:5]
            for k in (
                "first",
                "second",
                "arrival",
                "nextStep",
                "corrected",
                "targets",
                "weight",
            )
        }
    sources = []
    coeff = []
    for i, n in enumerate(past.RUNS):
        path = past.output(i)
        sources.append(factor.seal.sha(path))
        with np.load(path) as f:
            assert (
                int(f["trial"]) == n and str(f["predictions"]) == past.receipt.LOCKS[i]
            )
            assert float(f["error"]) < 1e-10
            cross = f["cross"][0]
        arrival = d["arrival"][i]
        p, q = d["first"][i], d["second"][i]
        ab = np.where(np.arange(64) >= arrival[:, None, None], cross, 0.0)
        delta = q - ab
        y = d["targets"][i, :, None, :]
        w = d["weight"][i, :, 0, :, :, None]
        grid = cells(p, q, ab, arrival, d["nextStep"][i], d["corrected"][i])
        assert grid["both"].shape == (2, 256, 9, 64)
        linear = 2 * (y - ab) * delta
        square = delta**2
        values = np.stack([(w * linear), (w * square)])
        terms = np.stack(
            [np.sum(values * (grid["both"] == k), axis=(1, 2, 3, 4)) for k in range(8)]
        )
        np.testing.assert_allclose(
            terms.sum(0), values.sum((1, 2, 3, 4)), rtol=1e-12, atol=1e-12
        )
        coeff.append(terms / (2 * 256 * 64))
    base = np.stack(coeff).mean(0).reshape(2, 2, 2, 2)
    groups = {
        "both": base,
        "observed": base.sum(0),
        "corrected": base.sum(1),
        "conflict": base.sum((0, 1)),
    }
    rates = {}
    for family, count in FAMILIES.items():
        linear, square = groups[family].reshape(count, 2).T
        assert (square >= 0).all() and not linear[square == 0].any()
        x = np.divide(linear, 2 * square, out=np.ones(count), where=square > 0).clip(
            0, 1
        )
        grad = linear - 2 * x * square
        assert (grad * (1 - x) <= 1e-15).all() and (-grad * x <= 1e-15).all()
        rates[family] = x.tolist()
    return {
        "run": 3582,
        "trials": past.RUNS,
        "inputs": sources,
        "replies": training.LOCK,
        "terms": np.stack(coeff).tolist(),
        "rates": rates,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(fit(), sort_keys=True, indent=2, allow_nan=False))
