"""R3881. Fit five direction tables with no objective from their held-out trial."""

import json

import numpy as np
import rtm_carry_online_budget_trial_minimum as minimum
import torch

joint = minimum.joint
prior = minimum.prior
ROOT = minimum.ROOT
SOURCE = ROOT / "rtm-autoresearch-3880-trial-minimum.json"
LOCK = "1dbb5173177a9d74d1dde6c63ce29be1a78d477836872555ecc429cc1ea0a16e"
PATH = ROOT / "rtm-autoresearch-3881-cross-fit.json"


def maximize(b, c, target, raw):
    def values(x):
        return b @ x - c @ (x * x) - target

    def best(w):
        x = joint.optimum(b, c, w)
        x[~c.any(0)] = 0.8
        return x

    w = np.full(20, 1 / 20)
    lower, upper = -np.inf, np.inf
    for it in range(2000):
        beta = best(w)
        g = values(beta)
        if (w @ g) < upper:
            witness = w.copy()
            upper = float(w @ g)
        if g.min() > lower:
            candidate = beta.copy()
            lower = float(g.min())
        if upper - lower < 1e-7:
            break
        i = np.where(w > 1e-13, g, -np.inf).argmax()
        j = g.argmin()
        if i == j:
            break
        shift = np.eye(20)[j] - np.eye(20)[i]
        left, right = 0.0, w[i] - 1e-14
        for _ in range(36):
            mid = (left + right) / 2
            if shift @ values(best(w + mid * shift)) < 0:
                left = mid
            else:
                right = mid
        w += left * shift
        assert w.min() >= 0 and abs(w.sum() - 1) < 1e-12
    cert = joint.certify(b, c, target, witness)
    check = raw(candidate)
    error = max(abs(cert - upper), abs(check - values(candidate)).max())
    assert error < 1e-8 and check.min() <= cert + 1e-8
    return candidate, {
        "iterations": it + 1,
        "cells": int(c.any(0).sum()),
        "weights": witness.tolist(),
        "margins": check.reshape(4, 5).tolist(),
        "lower": float(check.min()),
        "upper": cert,
        "error": float(error),
    }


def one(parts, held):
    chosen = [i for i in range(5) if i != held]
    assert held not in chosen and len(chosen) == 4
    b = np.zeros((20, 256))
    c = np.zeros_like(b)
    subset = [parts[2 * i + t] for i in chosen for t in range(2)]
    for j, (keys, d, r, m) in enumerate(subset):
        for k in range(5):
            pos = 5 * (j // 2) + k
            b[pos] += np.bincount(keys[4], 2 * m[k] * r * d, minlength=256)
            c[pos] += np.bincount(keys[4], m[k] * d**2, minlength=256)
    target = np.zeros(20)
    target[::5] = (b - c)[::5].sum(-1)

    def literal(beta):
        gains = np.zeros((4, 5))
        for j, (keys, d, r, m) in enumerate(subset):
            gains[j // 2] += m @ (r**2 - (r - d * beta[keys[4]]) ** 2)
        return gains.ravel() - target

    beta, result = maximize(b, c, target, literal)
    return {**result, "beta": beta.tolist(), "training": chosen, "excluded": held}


def report():
    assert joint.fallback.previous.sha(SOURCE) == LOCK
    prior.dual.prepare()
    parts, counts = minimum.objectives()
    folds = [one(parts, i) for i in range(5)]
    b, c, target, raw = minimum.moments(parts, 4, 256)
    ref = json.loads(SOURCE.read_text())
    base = np.array(ref["development"]["direction"]["beta"])
    np.testing.assert_allclose(
        raw(base).reshape(5, 5), ref["fit"]["direction"]["margins"], atol=1e-8, rtol=0
    )
    for i, row in enumerate(folds):
        # Only after fitting, reconstruct both included and excluded objectives.
        beta = np.array(row["beta"])
        values = raw(beta).reshape(5, 5)
        np.testing.assert_allclose(
            values.ravel(), b @ beta - c @ (beta**2) - target, atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            values[row["training"]], row["margins"], atol=1e-8, rtol=0
        )
        row["heldMargins"] = values[i].tolist()
    print(
        json.dumps(
            {
                "run": 3881,
                "registration": "39b3e61a",
                "prior": LOCK,
                "counts": counts,
                "folds": folds,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
