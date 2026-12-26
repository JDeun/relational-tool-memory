"""R5376. Choose pooling strength using archived verification histories only."""

import hashlib
import json

import numpy as np
import rtm_carry_online_budget_stream_refit as refit
import torch

REG = "6a82c535eb82d0fab79b743369093812e156a263"
LOCK = "171c5745c1deced7b1d9fdf3083e9b980e72850e9fa8cacfae4bac249e467a3b"
GRID = (0.0, 1 / 16, 1 / 4, 1.0, 4.0, 16.0, "pooled")
BASE = GRID.index(1.0)


def estimates(s):
    if s.shape != (4, 2, 24) or not np.isfinite(s).all() or (s[:, 0] < 0).any():
        raise ValueError("Invalid trust statistics")
    a, b = s[:, 0], s[:, 1]
    total = a.sum(1, keepdims=True)
    g = np.divide(
        b.sum(1, keepdims=True), total, out=np.zeros_like(total), where=total > 0
    ).clip(0, 1)
    rates = []
    for strength in GRID:
        rate = np.broadcast_to(g, a.shape).copy()
        if strength != "pooled":
            w = total / 24 * strength
            np.divide(b + w * g, a + w, out=rate, where=a + w > 0)
        rates.append(rate.clip(0, 1))
    return np.stack(rates)


def choose(scores):
    if scores.shape != (len(GRID), 4) or not np.isfinite(scores).all():
        raise ValueError("Invalid held-out gains")
    return np.array([np.flatnonzero(v.max() - v <= 1e-12)[-1] for v in scores.T])


def fit(folds):
    if folds.shape != (4, 4, 2, 24):
        raise ValueError("Expected four archived repeats")
    cv = []
    held = []
    for i, part in enumerate(folds):
        # Sum the other repeats directly so even their roundoff is independent of part.
        train = np.delete(folds, i, axis=0).sum(0)
        r = estimates(train)
        held.append(r)
        cv.append(np.stack([refit.benefit(part, r[BASE], rate) for rate in r]))
    scores = np.stack(cv)
    picked = choose(scores.sum(0))
    all_rates = estimates(folds.sum(0))
    final = all_rates[picked, np.arange(4)]
    return scores, picked, final, np.stack(held)


def report():
    folds = np.zeros((4, 2, 4, 2, 24))
    counts = np.zeros((4, 2, 4), dtype=int)

    def add(i, a, u, value):
        folds[i, a, u] += value
        counts[i, a, u] += 1

    ref = refit.report(observe=add)
    assert (counts == 30).all()
    raw = (json.dumps(ref, sort_keys=True, allow_nan=False) + "\n").encode()
    assert hashlib.sha256(raw).hexdigest() == LOCK
    stats = folds[:, 1]
    error = max(
        float(abs(folds.sum(0) - ref["moments"]).max()),
        float(abs(estimates(stats.sum(0))[BASE] - ref["rates"][1]).max()),
    )
    assert error < 1e-10, error
    scores, picked, final, held = fit(stats)
    assert (scores[:, BASE] == 0).all()
    return {
        "run": 5376,
        "registration": REG,
        "source": LOCK,
        "train": ref["train"],
        "arms": ref["arms"],
        "grid": GRID,
        "baseline": BASE,
        "foldStats": stats.tolist(),
        "error": error,
        "foldGains": scores.tolist(),
        "selected": [GRID[k] for k in picked],
        "heldRates": held[:, picked, np.arange(4)].tolist(),
        "rates": final.tolist(),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
