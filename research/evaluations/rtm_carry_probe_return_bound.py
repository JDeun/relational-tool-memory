"""R1869. A hindsight certificate for every mixture of monotone discount rules."""

import json

import numpy as np
import rtm_carry_probe_return_score as previous
import rtm_monotone_limit as pava
import torch

LOCK = "aff8359f5cb44417ca1a802d933f34592b348634c48a35ecbeaec599d7c107da"


def vertex(grad, bins):
    # All bounded monotone gates are convex mixtures of suffix indicators
    # (including the empty suffix). Never split observations tied on a score.
    best = 0.0
    rule = np.zeros_like(grad)
    for idx in bins:
        suffix = np.cumsum(np.bincount(idx, weights=grad)[::-1])[::-1]
        i = suffix.argmin()
        if suffix[i] < best:
            best = suffix[i]
            rule = (idx >= i).astype(float)
    np.testing.assert_allclose(grad @ rule, best, atol=1e-10, rtol=1e-12)
    return rule


def bound(scores, d, t):
    n = len(d)
    assert scores.shape[1] == n and np.isfinite(scores).all()
    bins = [np.unique(r, return_inverse=True)[1] for r in scores]

    def gain(z):
        return float(np.mean(2 * d * t * z - (d * z) ** 2))

    separate = []
    starts = []
    for r in scores:
        z, slack = pava.solve(r, d, t)
        starts.append(z)
        separate.append(gain(z) + slack)
    z = starts[np.argmax(separate)]
    free = gain((d * (2 * t - d) > 0).astype(float))
    upper = float("inf")
    for it in range(1024):
        grad = 2 * d * (d * z - t)
        direction = vertex(grad, bins) - z
        gap = float(-(grad @ direction))
        assert gap >= -1e-10
        lower = gain(z)
        upper = min(upper, lower + max(0.0, gap) / n)
        if upper - lower < 1e-9:
            break
        curvature = 2 * ((d * direction) ** 2).sum()
        assert curvature > 0
        if it < 1023:
            z = z + min(gap / curvature, 1.0) * direction
    # For binary y and probabilities on a line segment, one endpoint is optimal.
    assert max(separate) - 1e-11 <= lower <= free + 1e-11 and upper >= lower - 1e-11
    return {
        "n": n,
        "individualUpper": separate,
        "mixtureLower": lower,
        "mixtureUpper": upper + 1e-12,
        "iterations": it + 1,
        "arbitrary": free,
    }


def report():
    p, rates, lag = previous.load(LOCK)
    y = previous.prev.direct.load()[3]
    assert np.isin(y, [0, 1]).all() and np.all((p >= 0) & (p <= 1))

    def panel(a, r, l, target):
        selected = l > 0
        return bound(
            r[1:5, selected], (a[-1] - a[0])[selected], (target - a[0])[selected]
        )

    rows = [panel(p[:, j], rates[:, j], lag[j], y[j]) for j in range(3)]
    return {
        "run": 1869,
        "source": LOCK,
        "hindsight": True,
        "newTargets": 0,
        "names": previous.trial.NAMES[1:5],
        "panels": rows,
        "pooled": panel(p, rates, lag, y),
        "excluded": any(v["mixtureUpper"] < 0.0005 for v in rows),
        "predictionMet": all(
            v["mixtureUpper"] < 0.0005 <= v["arbitrary"] for v in rows
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    pava.check()
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
