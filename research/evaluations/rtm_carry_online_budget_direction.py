"""R3271–3276. Fit reliance on all but one trial, test only on the excluded trial."""

import json

import numpy as np
import rtm_carry_online_budget_replies as data

LOCK = "984aa1a4139c42ccbf00946f4162fa10d33395ed64ea8ffa94bbd1da63b9b9af"
NAMES = ("full", "common20", "four", "six")
WHOLE = np.array([k.endswith("/all") for k in data.TAGS])
COLLAPSE = np.array([0, 1, 1, 2, 3, 3])


def load():
    assert data.sha(data.PATH) == LOCK
    with np.load(data.PATH) as f:
        assert tuple(f["runs"]) == data.RUNS and tuple(f["policies"]) == data.POLICIES
        assert tuple(f["phases"]) == data.PHASES
        assert tuple(f["sources"]) == (
            data.sha(data.SOURCE),
            data.sha(data.fit.trial.RESULT),
        )
        return {k: f[k] for k in f.files}


def cells(first, second, arrival, next_step, corrected):
    times = np.arange(first.shape[-1])
    start = arrival[:, None, None]
    current = np.maximum(times, start)
    p = np.take_along_axis(first, start, -1)
    diff = np.take_along_axis(second, start, -1) - p
    conflict = (first - p) * diff < 0
    later = current >= next_step[:, None, None]
    out = corrected[..., None] * 3 + later.astype(int) + (later & conflict)
    # No future answer is available before arrival.
    return np.where(times >= start, out, 0)


def aggregate(y, first, second, weight, cell, masks, count):
    # Each group has the same denominator for all reliance cells.
    delta = second - first
    b = 2 * (y[:, None] - first) * delta
    a = delta**2
    raw = np.stack((b, a))
    sums = np.stack(
        [np.einsum("khp,shpt->ksht", weight, raw * (cell == c)) for c in range(count)],
        -1,
    )
    groups = []
    for sl in (slice(128), slice(128, 256)):
        for m in masks:
            assert m[sl].any()
            groups.append(sums[:, :, sl][:, :, m[sl]].mean(2))
    return np.stack(groups, 1)


def coefficients(d, classify=cells, count=6):
    panel = []
    for i in range(len(data.RUNS)):
        rows = []
        for t in range(2):
            first, second = d["first"][i, t], d["second"][i, t]
            cell = classify(
                first, second, d["arrival"][i], d["nextStep"][i], d["corrected"][i]
            )
            assert cell.shape == first.shape and cell.min() >= 0 and cell.max() < count
            rows.append(
                aggregate(
                    d["targets"][i],
                    first,
                    second,
                    d["weight"][i, t],
                    cell,
                    d["masks"][i],
                    count,
                )
            )
        panel.append(np.concatenate(rows, 1))
    result = np.stack(panel)
    assert result.shape == (7, 4, 24, 2, count) and np.isfinite(result).all()
    return result


def optimize(train):
    b, a = np.moveaxis(train, -2, 0)
    assert (a >= 0).all() and not b[a == 0].any()
    return np.clip(np.divide(b, 2 * a, out=np.zeros_like(b), where=a > 0), 0.0, 1.0)


def fit(train):
    full = np.ones_like(train[:, 0])
    four = optimize(train @ np.eye(4)[COLLAPSE])[:, COLLAPSE]
    six = optimize(train)
    return np.stack([full, full * 0.2, four, six], 1)


def crossfit(coef, fitter=fit):
    train = coef[:, :, WHOLE].mean(2)
    rates = np.stack(
        [fitter(np.delete(train, i, axis=0).mean(0)) for i in range(len(train))]
    )
    gain = np.einsum("rktc,rkmc->rktm", coef[:, :, :, 0], rates) - np.einsum(
        "rktc,rkmc->rktm", coef[:, :, :, 1], rates**2
    )
    return rates, gain


def summary(values):
    overall = values[:, WHOLE].reshape(28, -1)
    losses = (values[:, ~WHOLE] < 0).sum((0, 1))
    mean = overall.mean(0)
    wins = (overall[:, -1, None] > overall[:, :-1]).sum(0)
    passed = (
        (wins >= 15).all()
        and (mean[-1] > mean[:-1]).all()
        and (losses[-1] <= losses[:-1]).all()
    )
    return {
        "pass": bool(passed),
        "mean": mean.tolist(),
        "losses": losses.tolist(),
        "wins": wins.tolist(),
        "positive": (overall > 0).sum(0).tolist(),
    }


def pack(rates, gain, names):
    return {
        policy: {
            **summary(gain[:, k]),
            "trials": {
                n: {
                    "rates": dict(zip(names, rates[i, k].tolist(), strict=True)),
                    "rows": dict(zip(data.TAGS, gain[i, k].tolist(), strict=True)),
                }
                for i, n in enumerate(data.RUNS)
            },
        }
        for k, policy in enumerate(data.POLICIES)
    }


def check_baselines(gain):
    history = json.loads(data.SOURCE.read_text())["rows"]
    new = json.loads(data.fit.trial.RESULT.read_text())["rows"]
    for i, n in enumerate(data.RUNS):
        for k, policy in enumerate(data.POLICIES):
            for t, tag in enumerate(data.TAGS):
                if n == 3246:
                    assert abs(gain[i, k, t, 0] - new[tag]["mean"][policy]) < 1e-15
                else:
                    np.testing.assert_allclose(
                        gain[i, k, t, :2],
                        history[str(n)][policy][tag][:2],
                        atol=1e-15,
                        rtol=0,
                    )


def report():
    d = load()
    coef = coefficients(d)
    rates, gain = crossfit(coef)
    check_baselines(gain)
    return {
        "run": 3276,
        "source": LOCK,
        "methods": NAMES,
        "cells": [
            "confirmed",
            "confirmedLater",
            "confirmedConflict",
            "corrected",
            "correctedLater",
            "correctedConflict",
        ],
        "policies": pack(rates, gain, NAMES),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
