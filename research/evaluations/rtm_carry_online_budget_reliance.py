"""R3255–3262. Separate the decision to recheck from reliance after a reply."""

import itertools
import json

import numpy as np
import rtm_carry_online_budget_backbones as trial
import torch

p = trial.primary
a = p.a
seal = p.seal
POLICIES = ("error", "variance", "direct", "internal")
CELLS = ("confirmed", "confirmedLater", "corrected", "correctedLater")
GRID = np.array(list(itertools.product(np.arange(5) / 4, repeat=4)))


def allocation(z):
    indices = [a.NAMES.index(k) for k in POLICIES]
    groups = []
    for h in range(0, 256, 32):
        x = z[:, h : h + 32]
        win, _ = trial.bounded.decisions(x)
        prob = a.integrate(x, np.zeros((32, 9, 64)), win)[-1]
        groups.append(prob[indices])
    weight = np.concatenate(groups, axis=1) * a.W
    np.testing.assert_allclose(weight.sum((1, 2)), 128, atol=1e-12, rtol=0)
    return weight


def contributions(one, two, y, steps, flips, prob):
    t = np.arange(64)
    arrived = t >= steps[:, 5, None, None] + 2
    later = t >= steps[:, 6, None, None]
    corrected = (flips >> 5) & 1
    cell = corrected[..., None] * 2 + later
    delta = two - one
    assert not np.any(np.where(arrived, 0, delta))
    b = 2 * (y[:, None] - one) * delta
    square = delta**2

    def reduce_paths(arr):
        return np.stack(
            [np.einsum("khp,hpt->kht", prob, arr * (cell == c)) for c in range(4)],
            axis=-1,
        )

    coefs = reduce_paths(b), reduce_paths(square)
    # Check the quadratic against directly mixed probabilities at non-grid values.
    for alpha in (np.zeros(4), np.ones(4), np.array([0.12, 0.36, 0.72, 0.91])):
        mixed = one + alpha[cell] * delta
        diff = (one - y[:, None]) ** 2 - (mixed - y[:, None]) ** 2
        check = np.sum(prob[..., None] * diff, axis=2)
        pred = coefs[0] @ alpha - coefs[1] @ (alpha**2)
        np.testing.assert_allclose(pred, check, rtol=0, atol=1e-15)
    return coefs


def search(rows):
    labels = list(rows)
    b, square = np.stack(list(rows.values()), axis=1)
    total = np.array([k.endswith("/all") for k in labels])
    assert total.sum() == 4 and len(labels) == 24 and (square >= 0).all()
    b1, a1 = b.sum(1), square.sum(1)
    # For alpha > 0, nonnegative gain is equivalent to B >= alpha * A.
    # Rows where A = 0 are structurally unchanged.
    assert not b1[a1 == 0].any()
    blocked = ((a1 > 0) & (b1 <= 0)) | (total & (a1 == 0))
    bounds = b1[a1 > 0] / a1[a1 > 0]
    upper = 0 if blocked.any() else min(1.0, float(bounds.min()))
    value = GRID @ b.T - (GRID**2) @ square.T
    worst = value[:, total].min(1)
    mean = value[:, total].mean(1)
    losses = (value[:, ~total] < 0).sum(1)
    safe = np.where(losses == 0)[0]
    best = max(safe, key=lambda j: (worst[j], mean[j]))
    improving = np.flatnonzero(worst > 0)
    return {
        "blocking": [k for k, bad in zip(labels, blocked, strict=True) if bad],
        "commonSupremum": upper,
        "unitLosses": int(losses[-1]),
        "positiveMinimumLosses": int(losses[improving].min())
        if improving.size
        else None,
        "protectedPositive": int((worst[safe] > 0).sum()),
        "bestProtected": GRID[best].tolist(),
        "minimum": float(worst[best]),
        "coefficients": {
            k: {
                "B": b[j].tolist(),
                "A": square[j].tolist(),
                "full": float(value[-1, j]),
                "selected": float(value[best, j]),
            }
            for j, k in enumerate(labels)
        },
    }


def report():
    items, key, doc = seal.load()
    report = json.loads(trial.RESULT.read_text())
    assert key == report["seal"]
    raw = []
    for item in items:
        path = seal.target(item["version"])
        assert seal.sha(path) == report["sources"][str(item["version"])]
        raw.append(p.decode(item, p.panel.b.fresh.read(path), key))
    y, phase = [np.concatenate(x) for x in zip(*raw, strict=True)]
    mask = p.masks(y, phase, items)
    with np.load(seal.data.PATH) as f:
        steps, flips = f["steps"], f["flips"]
    tables = {k: {} for k in POLICIES}
    for t, schedule in enumerate(p.SCHEDULES):
        b, square = contributions(
            doc["one"][t],
            doc["pairs"][t, :, :, 5],
            y,
            steps,
            flips,
            allocation(doc["scores"][:, t]),
        )
        for i, env in enumerate(p.gate.prior.ENVS):
            sl = slice(i * 128, (i + 1) * 128)
            for name, active in mask.items():
                tag = f"{env}/{schedule}/{name}"
                for j, policy in enumerate(POLICIES):
                    row = np.array([v[j, sl][active[sl]].mean(0) for v in (b, square)])
                    expected = report["rows"][tag]["mean"][policy]
                    assert abs((row[0] - row[1]).sum() - expected) < 1e-15
                    tables[policy][tag] = row
    return {
        "run": 3262,
        "source": seal.sha(trial.RESULT),
        "cells": CELLS,
        "gridSize": len(GRID),
        "policies": {k: search(v) for k, v in tables.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
