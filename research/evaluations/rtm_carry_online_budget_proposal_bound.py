"""R5289. Exact feasible accuracy tradeoff at the first affected cohort."""

import json

import numpy as np
import rtm_carry_online_budget_delayed_posterior as bayes
import torch

old = bayes.old
REG = "795fd1e33c5eba3e056320169db33f0c2f8f97ae"
LOCK = "71f2d05ca8b202adc549688c5f2a86b6c89554176ac89e5d4fc32a7860129656"
BATCH = 8
TOL = 1e-10


def dual(low, high):
    # At any multiplier the envelope chooses each cell's best action.
    points = {0.0}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        den = low[:, i] - low[:, j]
        vals = np.divide(
            high[:, j] - high[:, i], den, out=np.zeros(len(low)), where=den != 0
        )
        points.update(float(v) for v in vals if v >= 0)
    return min((float((high + z * low).max(1).mean()), z) for z in sorted(points))


def primal(low, high):
    # Standard form: one simplex per cell, and a surplus variable for safety.
    n = len(low)
    a = np.zeros((n + 1, 3 * n + 1))
    a[:n, :-1] = np.repeat(np.eye(n), 3, axis=1)
    a[-1, :-1] = -low.ravel()
    a[-1, -1] = 1
    b = np.r_[np.ones(n), 0.0]
    obj = np.r_[high.ravel(), 0.0]
    basis = np.arange(0, 3 * n + 1, 3)
    for step in range(5000):
        inverse_action = np.linalg.solve(a[:, basis], np.column_stack([a, b]))
        rhs = inverse_action[:, -1]
        assert rhs.min() >= -TOL
        reduced = obj - obj[basis] @ inverse_action[:, :-1]
        reduced[basis] = 0
        # Bland's rule handles degenerate pivots on the zero-surplus face.
        entering = np.flatnonzero(reduced > 1e-13)
        if not len(entering):
            x = np.zeros_like(obj)
            x[basis] = np.maximum(0, rhs)
            np.testing.assert_allclose(a @ x, b, atol=TOL, rtol=0)
            return x[:-1].reshape(n, 3), step
        j = entering[0]
        direction = inverse_action[:, j]
        ratios = np.divide(
            np.maximum(rhs, 0),
            direction,
            out=np.full(n + 1, np.inf),
            where=direction > 1e-13,
        )
        assert np.isfinite(ratios.min())
        ties = np.flatnonzero(ratios <= ratios.min() + 1e-13)
        basis[ties[np.argmin(basis[ties])]] = j
    raise RuntimeError("Simplex pivot limit")


def bound(low, high):
    if low.shape != high.shape or low.ndim != 2 or low.shape[1] != 3 or not len(low):
        raise ValueError("Expected three actions per cell")
    if low[:, 0].any() or high[:, 0].any() or not np.isfinite([low, high]).all():
        raise ValueError("First action must be keep")
    upper, z = dual(low, high)
    mix, pivots = primal(low, high)
    value = lambda u: float((mix * u).sum(1).mean())
    error = abs(value(high) - upper)
    assert value(low) >= -TOL and error <= TOL
    best = float(high.max(1).mean())
    return {
        "upper": upper,
        "price": z,
        "mix": mix.tolist(),
        "iterations": pivots,
        "safeHigh": value(high),
        "safeLow": value(low),
        "freeHigh": best,
        "freeLow": float(low.max(1).mean()),
        "gap": error,
        "cost": best - upper,
    }


def payoff(w, votes):
    # Marginalize paths and random pairings exactly in the affected cohort.
    sl = slice(BATCH * 32, (BATCH + 1) * 32)
    w = w[sl]
    assert abs(w.sum() - 16) < 1e-12
    v = votes[sl]
    false = ((v[:, :, 0] != 0) * w[..., None]).sum((0, 1)) / w.sum()
    correct = (
        (v[:, :, 1:] == np.array([2, 1])[None, None, :, None]) * w[..., None, None]
    ).sum((0, 1)).mean(0) / w.sum()
    return np.array([np.r_[0.0, p * correct - (1 - p) * false] for p in (0.01, 0.10)])


def observed(sample, votes, calibration, table):
    idx, route, u, side = sample
    choices = []
    prefix = None
    for scenario in ("fall", "frequent"):
        actual = np.repeat(old.SCENARIOS[scenario], 128)
        received = np.where(u < actual, side, 0)
        proposed = votes[idx, route, received]
        if prefix is not None:
            np.testing.assert_array_equal(prefix, proposed[:, :128])
        prefix = proposed[:, :128]
        rates = bayes.rates(proposed, np.asarray(table), *calibration[:2])["joint"]
        choices.append(old.select(rates, calibration[2])[:, BATCH])
    np.testing.assert_array_equal(*choices)
    return np.bincount(choices[0], minlength=3) / len(u)


@torch.no_grad()
def report():
    path = old.ctx.ROOT / "rtm-autoresearch-5288-delayed-posterior.json"
    assert old.transfer.pred.sha(path) == LOCK
    prior = json.loads(path.read_text())
    ref = old.ctx.ROOT / "rtm-autoresearch-5281-proposal-rate.json"
    assert old.transfer.pred.sha(ref) == prior["source"]
    prev = json.loads(ref.read_text())
    source = old.ctx.ROOT / "rtm-autoresearch-5279-binding-margin.json"
    assert old.transfer.pred.sha(source) == prev["source"]
    orig = json.loads(source.read_text())
    x, signals, hashes, _ = old.ctx.train_rows()
    assert (
        hashes == orig["training"]
        and old.transfer.pred.sha(old.transfer.QWEN) == orig["reads"]
    )
    test = old.records(old.ctx.fit(x, signals, True), orig["thresholds"], False)
    cells = {}
    for key, (w, data, err) in test.items():
        sample = old.draw(err, old.SEEDS[0 if key.startswith("usual/") else 1])
        for m, v in data.items():
            p = observed(
                sample, v, prev["calibration"][str(m)], prior["tables"][str(m)]
            )
            cells.setdefault(m[0], []).append(
                {
                    "key": key,
                    "seedIndex": m[1],
                    "payoff": payoff(w, v).tolist(),
                    "prob": p.tolist(),
                }
            )
    results = {}
    for name, rows in cells.items():
        low, high = np.stack([r["payoff"] for r in rows], axis=1)
        probs = np.array([r["prob"] for r in rows])
        assert len(rows) == (4 if name == "conditional" else 20)
        results[name] = {
            **bound(low, high),
            "observedLow": float((low * probs).sum(1).mean()),
            "observedHigh": float((high * probs).sum(1).mean()),
        }
    return {
        "run": 5289,
        "exploratory": True,
        "registration": REG,
        "source": LOCK,
        "cohort": 9,
        "actions": ["keep", "strict", "old"],
        "cells": cells,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
