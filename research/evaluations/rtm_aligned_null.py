"""R1070. Expected hindsight lift under a calibrated control, and sensitivity."""

import json

import numpy as np
import rtm_aligned_trust as trust
import torch


def null(x, y):
    p = x[..., 0]
    assert x.shape[:-1] == y.shape and np.isin(y, [0, 1]).all()
    assert np.all((0 <= x) & (x <= 1))
    losses = np.stack([x**2, (1 - x) ** 2], -1)
    weights = np.stack([1 - p, p], -1)
    marginal = (losses * weights[..., None, :]).sum(-1)
    np.testing.assert_allclose(
        marginal,
        p[..., None] * (1 - p[..., None]) + (x - p[..., None]) ** 2,
        rtol=0,
        atol=1e-12,
    )
    diff = losses[..., 0, :] - losses.min(-2)
    actual = (p - y) ** 2 - ((x - y[..., None]) ** 2).min(-1)
    expected = (diff * weights).sum(-1)
    np.testing.assert_allclose(
        actual - expected, (y - p) * (diff[..., 1] - diff[..., 0]), atol=1e-12, rtol=0
    )
    return actual, expected


def ceiling(p, lo, hi, eps):
    def gain(q):
        # With q fixed, the closest feasible forecast minimizes expected Brier.
        return (p - q) ** 2 - (np.clip(q, lo, hi) - q) ** 2

    return np.maximum(gain(np.maximum(0, p - eps)), gain(np.minimum(1, p + eps)))


def threshold(x, target):
    p = x[..., 0]
    lo = x.min(-1)
    hi = x.max(-1)

    def bound(e):
        return float(ceiling(p, lo, hi, e).mean())

    vals = {str(e): bound(e) for e in (0.01, 0.025, 0.05, 0.1, 1)}
    assert np.all(np.diff(list(vals.values())) >= -1e-12)
    if vals["1"] < target:
        return vals, None
    a, b = 0.0, 1.0
    for _ in range(48):
        mid = (a + b) / 2
        if bound(mid) < target:
            a = mid
        else:
            b = mid
    assert bound(a) < target <= bound(b)
    return vals, [a, b]


def report():
    _, x, _, _, y, _, ids = trust.inputs()
    old = json.loads((trust.root / "rtm-autoresearch-1067-trust.json").read_bytes())
    assert old["heldIDs"] == ids and old["arms"] == list(trust.ARMS)
    assert old["source"] == trust.b.decoder.sha256_file(trust.REPORT)
    samples = np.random.default_rng(90801).integers(4, size=(50000, 4, 4))
    out = {}
    for k, v, t in zip(trust.direct.phases.IDS, x, y, strict=True):
        row = old["panels"][str(k)]
        actual, expected = null(v, t)
        np.testing.assert_allclose(
            actual.mean(),
            row["references"]["removed"] - row["policies"]["request"]["brier"],
            rtol=0,
            atol=1e-12,
        )
        diff = actual - expected
        blocks = diff.reshape(4, 4, -1).mean(-1)
        bounds = np.quantile(
            blocks[np.arange(4)[None, :, None], samples].mean((1, 2)), [0.025, 0.975]
        )
        limits, eps = threshold(v, 0.0005)
        out[k] = {
            "observed": float(actual.mean()),
            "expected": float(expected.mean()),
            "excess": float(diff.mean()),
            "bounds": bounds.tolist(),
            "blocks": blocks.tolist(),
            "gainCeiling": limits,
            "minimumRadius": eps,
        }
    return {
        "run": 1070,
        "source": trust.b.decoder.sha256_file(trust.REPORT),
        "heldTargets": int(y.size),
        "newTargets": 0,
        "panels": out,
        "exceedsNull": all(r["bounds"][0] > 0 for r in out.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trust.b.decoder.print_report(report())
