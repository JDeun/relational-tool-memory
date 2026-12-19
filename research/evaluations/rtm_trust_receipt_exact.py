"""R1506. Integer proof of a one-bit upper bound at arbitrary supplied tangents."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import rtm_trust_receipt_isotonic as m
import torch

W, A = 2**40, 2**30


def distribution(weights):
    scaled = np.asarray(weights) * W
    assert np.isfinite(scaled).all() and scaled.min() >= 0
    result = np.floor(scaled).astype(np.int64)
    for row, values in zip(result, scaled, strict=True):
        left = int(W - row.sum())
        assert 0 <= left <= len(row)
        row[np.argsort(row - values, kind="stable")[:left]] += 1
    assert (result.sum(1) == W).all() and result.min() >= 0
    return result


def dyadic(arr):
    pairs = [float(x).as_integer_ratio() for x in arr.flat]
    d = max(v for _, v in pairs)
    assert all(d % v == 0 for _, v in pairs)
    return np.asarray([u * (d // v) for u, v in pairs], dtype=object).reshape(
        arr.shape
    ), d


def reconstruct(raw, k, sl):
    r, p, q, y = m.cases(raw, k, sl)
    indices = np.arange(256).reshape(16, 16)[sl]
    mass, _ = dyadic(raw["mass"][indices])
    exact = np.empty_like(r, dtype=object)
    for i, j in np.ndindex(indices.shape):
        ix = indices[i, j]
        t, s = map(int, raw["policies"][k][ix])
        for flip in range(2):
            bit = int(raw["flags"][ix, s]) ^ flip
            u, v = [a for a in range(4) if ((a >> s) & 1) == bit]
            exact[i, j, flip] = mass[i, j, :, u] + mass[i, j, :, v]
            np.testing.assert_array_equal(
                r[i, j, flip], raw["mass"][ix, :, u] + raw["mass"][ix, :, v]
            )
            np.testing.assert_array_equal(q[i, j, flip, :t], raw["base"][ix, :t])
            np.testing.assert_array_equal(
                q[i, j, flip, t:], raw["conditional"][ix, t:, s, bit]
            )
    return (r, p, q, y), exact


def upper(order, constant, gradient, denominator):
    groups = defaultdict(int)
    for key, g in zip(order.flat, gradient.flat, strict=True):
        groups[key] += int(g)
    suffix = best = 0
    for key in sorted(groups, reverse=True):
        suffix += groups[key]
        best = max(best, suffix)
    value = Fraction(sum(map(int, constant.flat)) + best, denominator)
    return {
        "points": len(groups),
        "numerator": str(value.numerator),
        "denominator": str(value.denominator),
        "upper": float(value),
        "below": 2000 * value.numerator < value.denominator,
    }


def tangent(p, q, y, w, t):
    n, l, _, h = q.shape
    assert p.shape == y.shape == (n, l, h) and np.isin(y, [0, 1]).all()
    assert w.shape == (n, l + 1) and np.issubdtype(w.dtype, np.integer)
    assert w.min() >= 0 and w.max() <= W and (w.sum(1) == W).all()
    assert t.shape == q.shape and np.issubdtype(t.dtype, np.integer)
    values, d = dyadic(np.concatenate((p[:, :, None], q), 2))
    base = values[:, :, :1]
    delta = values[:, :, 1:] - base
    b = 2 * (y[:, :, None].astype(object) * d - base) * delta
    c = delta**2
    z = t.astype(object)
    prob = np.stack((W - w[:, 1:], w[:, 1:]), 2)[..., None].astype(object)
    return (
        prob * c * z * z,
        prob * (b * A * A - 2 * c * z * A),
        W * d * d * A * A * n * l * h,
    )


def verify(raw, k, sl, saved):
    (r, p, q, y), exact = reconstruct(raw, k, sl)
    w = distribution(saved["weights"])
    ix, b, c = m.terms(r, p, q, y)
    t = m.response(w / W, ix, b, c)[0]
    z = np.rint(t[ix].reshape(q.shape) * A).astype(np.int64)
    args = tangent(p, q, y, w, z)
    return {
        "weights": w.tolist(),
        "contacts": m.err.trial.digest(z.tolist()),
        "stored": upper(r, *args),
        "massSum": upper(exact, *args),
    }


def evaluate(raw, source):
    assert source["basis"] == m.err.LOCK and source["run"] == 1505
    return {
        "run": 1506,
        "basis": m.err.LOCK,
        "newTargets": 0,
        "source": m.err.trial.digest(source),
        "weightScale": W,
        "contactScale": A,
        "policies": {
            k: {
                label: verify(raw, k, sl, src[label])
                for label, sl in m.err.PANELS.items()
            }
            for k, src in source["policies"].items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("basis", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    m.err.trial.b.decoder.print_report(
        evaluate(m.err.inputs(args.basis), json.loads(args.source.read_text()))
    )
