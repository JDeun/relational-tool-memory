"""R1503. A supporting line from a worst placement bounds all common trust coefficients."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_receipt_errors as err
import torch


def coefficients(y, base, branches):
    assert y.shape == base.shape and branches.shape == (len(y), 2, y.shape[1])
    delta = branches - base[:, None, :]
    b = (2 * (y - base)[:, None, :] * delta).mean(-1)
    c = (delta**2).mean(-1)
    return np.stack((b, c), -1).reshape(-1, 16, 2, 2)


def polynomials(params):
    # Choices per domain are none, or exactly one of the 16 selected bits.
    plain = params[:, :, 0]
    total = plain.mean(1, keepdims=True)
    return np.concatenate((total, total + (params[:, :, 1] - plain) / 16), axis=1)


def support(poly, x):
    assert 0 <= x <= 1 and poly.shape[0] % 8 == 0
    b, c = poly.transpose(2, 0, 1)
    assert c.min() >= 0 and np.isfinite(poly).all()
    idx = np.arange(len(b))
    gains = x * b - x * x * c
    slope = b - 2 * x * c
    placement = gains.argmin(1) if x > 0 else slope.argmin(1)
    values = gains[idx, placement].reshape(-1, 8).mean(1)
    deriv = slope[idx, placement].reshape(-1, 8).mean(1)
    k = values.argmin() if x > 0 else deriv.argmin()
    return float(values[k]), float(deriv[k]), values.tolist()


def solve(poly):
    lo, hi = 0.0, 1.0
    _, right, _ = support(poly, 0.0)
    upper = np.inf
    best = -np.inf
    for x in (0.0, 1.0):
        val, s, _ = support(poly, x)
        upper = min(upper, val + max(-x * s, (1 - x) * s))
        if val > best:
            best, alpha = val, x
    for _ in range(48):
        x = (lo + hi) * 0.5
        val, s, _ = support(poly, x)
        if val > best:
            best, alpha = val, x
        if s > 0:
            lo = x
        else:
            hi = x
        upper = min(upper, val + max(0.0, s * (hi - x), s * (lo - x)))
    assert best - 1e-13 <= upper <= best + 1e-12
    if right <= 0:
        assert best <= 1e-13
    return {
        "slopeAtZero": right,
        "alpha": alpha,
        "gain": best,
        "upper": float(max(upper, best) + 1e-12),
        "byPanel": support(poly, alpha)[2],
        "fullTrust": support(poly, 1.0)[2],
    }


def evaluate(raw, ref):
    assert ref["basis"] == err.LOCK and ref["run"] == 1502
    out = {}
    for name, a in raw["policies"].items():
        both = err.branches(raw, a)
        params = coefficients(raw["labels"], raw["base"], both)
        poly = polynomials(params)
        result = solve(poly)
        for j, (label, sl) in enumerate(err.PANELS.items()):
            result[label] = solve(poly[sl])
            old = ref["policies"][name]["none"]["worst1"][label]
            assert abs(old["gain"] - result["fullTrust"][j]) < 1e-12
            np.testing.assert_allclose(
                old["byCohort"],
                (poly[sl, :, 0] - poly[sl, :, 1]).min(1),
                atol=1e-12,
                rtol=0,
            )
        out[name] = result
    return {
        "run": 1503,
        "basis": err.LOCK,
        "parent": err.trial.digest(ref),
        "newTargets": 0,
        "policies": out,
    }


if __name__ == "__main__":
    import json

    p = argparse.ArgumentParser()
    p.add_argument("basis", type=Path)
    p.add_argument("ref", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    err.trial.b.decoder.print_report(
        evaluate(err.inputs(args.basis), json.loads(args.ref.read_bytes()))
    )
