"""R1505. Empirical upper bounds for every nondecreasing reply weight, per panel."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_receipt_adaptive as adaptive
import torch

err = adaptive.err


def isotonic(b, c):
    """Maximize sum b*t-c*t^2, 0 <= t[0] <= ... <= t[-1] <= 1."""
    assert b.shape == c.shape and b.ndim == 1 and c.min() >= 0
    assert np.all(b[c == 0] == 0) and np.isfinite((b, c)).all()
    stack = []
    for v, w in zip(b.tolist(), c.tolist(), strict=True):
        n = 1
        t = v / (2 * w) if w else 0.0
        while stack and stack[-1][0] > t:
            _, a, d, m = stack.pop()
            n += m
            v += a
            w += d
            t = v / (2 * w) if w else 0.0
        stack.append((t, v, w, n))
    t = np.repeat([a[0] for a in stack], [a[-1] for a in stack]).clip(0, 1)
    assert t.shape == b.shape and (np.diff(t) >= 0).all()
    return t


def ceiling(b, c, t):
    # For every feasible u the tangent is c*t^2+(b-2*c*t)*u.
    # The maximum of the linear part is the greatest suffix sum, including empty.
    g = b - 2 * c * t
    return float(c @ (t**2) + max(0.0, np.cumsum(g[::-1]).max()))


def terms(r, base, reply, y):
    assert r.shape == reply.shape and r.shape[2] == 2 and r.ndim == 4
    assert base.shape == y.shape == r.shape[:2] + r.shape[3:]
    d = reply - base[:, :, None, :]
    b = 2 * (y - base)[:, :, None, :] * d
    c = d**2
    _, ix = np.unique(r.ravel(), return_inverse=True)
    return ix.ravel(), b, c


def worst(values):
    # Columns indicate no flips, then one flipped answer per possible history.
    n, m, _, _ = values.shape
    v = values.mean(3)
    sums = v[:, :, 0].mean(1, keepdims=True)
    scenarios = np.concatenate([sums, sums + (v[:, :, 1] - v[:, :, 0]) / m], axis=1)
    idx = scenarios.argmin(1)
    return float(scenarios[np.arange(n), idx].mean()), idx, scenarios


def response(weights, ix, b, c):
    n, m, _, h = b.shape
    assert weights.shape == (n, m + 1) and weights.min() >= 0
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-13, rtol=0)
    alt = weights[:, 1:]
    probability = np.stack((1 - alt, alt), 2)[..., None] / (n * m * h)
    u, v = [np.bincount(ix, weights=(coef * probability).ravel()) for coef in (b, c)]
    t = isotonic(u, v)
    bound = ceiling(u, v, t)
    value = float((t * (u - v * t)).sum())
    assert -1e-12 <= bound - value < 1e-10
    return t, bound, value


def solve(r, base, reply, y, steps=128):
    ix, b, c = terms(r, base, reply, y)
    n, m, _, _ = b.shape
    weights = np.full((n, m + 1), 1 / (m + 1))
    best = 0.0
    top = float("inf")
    trace = []
    avg = 0.0
    chosen = None
    for i in range(steps):
        t, bound, val = response(weights, ix, b, c)
        f = t[ix].reshape(b.shape)
        lower, flip, scenarios = worst(f * (b - f * c))
        np.testing.assert_allclose(
            (weights * scenarios).sum(1).mean(), val, rtol=0, atol=1e-12
        )
        avg = avg + (f - avg) / (i + 1)
        smooth = worst(avg * (b - avg * c))[0]
        best = max(best, lower, smooth)
        if bound < top:
            top = bound
            chosen = weights.copy()
        assert best <= top + 1e-12
        if i in (0, 1, 3, 7, 15, 31, 63, steps - 1):
            trace.append([i + 1, top, best, bound, lower, smooth])
        eta = 2 / (i + 3)
        weights *= 1 - eta
        weights[np.arange(n), flip] += eta
    assert chosen is not None
    assert abs(response(chosen, ix, b, c)[1] - top) <= 1e-12
    return {
        "maxGainUpper": float(top + 1e-12),
        "feasible": best,
        "weights": chosen.tolist(),
        "trace": trace,
        "points": int(ix.max() + 1),
        "stepCount": steps,
    }


def cases(raw, k, sl):
    a = raw["policies"][k]
    r, _, active = adaptive.evidence(raw["mass"], a, raw["flags"])
    q = err.branches(raw, a)
    np.testing.assert_array_equal(
        q[~np.broadcast_to(active, q.shape)],
        np.broadcast_to(raw["base"][:, None], q.shape)[
            ~np.broadcast_to(active, q.shape)
        ],
    )

    def select(arr):
        return arr.reshape(16, 16, *arr.shape[1:])[sl]

    return tuple(map(select, (r, raw["base"], q, raw["labels"])))


def evaluate(raw):
    data = {}
    for k in ("horizon", "off"):
        out = {}
        for name, sl in err.PANELS.items():
            out[name] = solve(*cases(raw, k, sl))
        data[k] = out
    return {"run": 1505, "newTargets": 0, "basis": err.LOCK, "policies": data}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("basis", type=Path)
    torch.set_num_threads(1)
    err.trial.b.decoder.print_report(evaluate(err.inputs(p.parse_args().basis)))
