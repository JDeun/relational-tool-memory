"""R788. Empirical upper bounds for every nondecreasing, trust-only gate."""

from itertools import product

import numpy as np
import rtm_symmetric_trust as symmetric
import torch


def solve(r, d, t):
    # The gate predicts d*f(r) for the residual t = y - b.
    score, idx = np.unique(r, return_inverse=True)
    num = np.bincount(idx, weights=d * t)
    den = np.bincount(idx, weights=d * d)
    stack = []
    for i, (u, v) in enumerate(zip(num, den, strict=True)):
        if v == 0:
            continue
        start = i
        while stack and stack[-1][1] * v > u * stack[-1][2]:
            start, a, b = stack.pop()
            u += a
            v += b
        stack.append((start, u, v))
    z = np.zeros_like(score, dtype=float)
    end = len(score)
    for start, u, v in reversed(stack):
        z[start:end] = np.clip(u / v, 0.0, 1.0)
        end = start
    assert (np.diff(z) >= 0).all()
    # Every bounded nondecreasing vector is a mixture of suffix indicators.
    # The smallest suffix sum gives a global first-order lower bound on achievable loss.
    grad = 2 * (den * z - num)
    gap = (grad @ z - min(0.0, np.cumsum(grad[::-1]).min())) / len(r)
    assert abs(gap) < 1e-12
    return z[idx], abs(float(gap))


def check():
    rng = np.random.default_rng(78801)
    for n, repeat in product(range(1, 9), range(16)):
        r = rng.integers(0, n + 1, n)
        d = rng.normal(size=n)
        d[: repeat % 4] = 0
        t = rng.normal(size=n)
        z, _ = solve(r, d, t)
        best = np.inf
        bins = np.unique(r)
        for cuts in product((0, 1), repeat=len(bins) - 1):
            groups = np.searchsorted(bins[1:][np.asarray(cuts, dtype=bool)], r, side="right")
            v = np.bincount(groups, weights=d * d)
            u = np.bincount(groups, weights=d * t)
            ok = v > 0
            f = np.zeros_like(u)
            f[ok] = np.clip(u[ok] / v[ok], 0.0, 1.0)
            if (np.diff(f[ok]) >= 0).all():
                best = min(best, float(((t - d * f[groups]) ** 2).mean()))
        assert abs(float(((t - d * z) ** 2).mean()) - best) < 1e-12


def assess(rows):
    a, b, r, y = rows.T
    d = a - b
    z, slack = solve(r, d, y - b)
    loss = float(((y - b - d * z) ** 2).mean())
    baseline = float(((y - b - d * r) ** 2).mean())
    upper = baseline - loss + slack
    return {
        "paths": len(r),
        "uniqueTrust": len(np.unique(r)),
        "levels": len(np.unique(z)),
        "direct": baseline,
        "hindsightBrier": loss,
        "certificateGap": slack,
        "gainUpper": upper,
        "below002": upper < 0.002,
        "below0005": upper < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
    cohorts = {}
    combined = []
    for run, x, y, _, seal in symmetric.cohorts():
        a, b, _, r = np.moveaxis(x, -1, 0)
        rows = np.stack([a, b, r, np.broadcast_to(y[:, None, :], a.shape)], -1).reshape(-1, 4)
        combined.append(rows)
        cohorts[str(run)] = assess(rows) | {"source": seal}
    symmetric.b.decoder.print_report(
        {
            "run": 788,
            "newTargets": 0,
            "exhaustiveChecks": 128,
            "cohorts": cohorts,
            "pooled": assess(np.concatenate(combined)),
        }
    )
