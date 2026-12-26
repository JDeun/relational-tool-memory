"""R4629. Bounds on two R4388 gains with a common binary outcome per request."""

import argparse
import json
from itertools import product

import numpy as np
import rtm_carry_online_budget_short_forecasts as fc
import torch

SEAL = fc.ROOT / "rtm-autoresearch-4531-short-commitment.json"
LOCK = "7dde33707fcdbf7a1007e8d640fbab9fcf1e4c8f003064b5b8ed2103d99d39ed"


def bounds(a, b):
    # Each row is an affine gain a + b*y after integrating paths and training order.
    assert a.shape == b.shape and len(a) == 2 and a.ndim == 2
    offset = a.mean(1)

    def point(y):
        return offset + (b * y).mean(1)

    # The maximum of the weighted combination is piecewise linear in w.
    # The right derivative at zero plus the jumps locates a minimizer.
    d = b[0] - b[1]
    slope = (
        offset[0]
        - offset[1]
        + np.where((b[1] > 0) | ((b[1] == 0) & (d > 0)), d, 0).mean()
    )
    crossings = np.where(((b[0] > 0) & (b[1] < 0)) | ((b[0] < 0) & (b[1] > 0)))[0]
    cuts = -b[1, crossings] / d[crossings]
    order = cuts.argsort()
    slopes = slope + np.cumsum(abs(d[crossings[order]])) / b.shape[1]
    if slope >= 0:
        w = 0.0
    elif not len(slopes) or slopes[-1] < 0:
        w = 1.0
    else:
        w = float(cuts[order[np.searchsorted(slopes, 0.0)]])
    mix = np.array([w, 1 - w])
    linear = mix @ b
    upper = mix @ offset + np.maximum(linear, 0).mean()
    # Construct two binary witnesses for ties, plus both ends and the midpoint.
    near = abs(linear) <= 1e-15
    sets = [np.where(near, sign * d > 0, linear > 0) for sign in (1, -1)]
    sets.extend([b[0] > 0, b[1] > 0, b.sum(0) > 0])
    best = max((point(y) for y in sets), key=min)
    individual = offset + np.maximum(b, 0).mean(1)
    shared = offset.mean() + np.maximum(b.mean(0), 0).mean()
    cost = individual.mean() - shared
    loss = np.where(np.sign(b[0]) != np.sign(b[1]), abs(b).min(0), 0).mean() / 2
    assert abs(loss - cost) < 1e-15
    assert min(best) <= upper + 1e-15 and upper <= min(*individual, shared) + 1e-15
    active = (abs(b) > 2e-12).all(0)
    same = (b[0] > 0) == (b[1] > 0)
    return {
        "requests": b.shape[1],
        "agree": int(sum(active & same)),
        "oppose": int(sum(active & ~same)),
        "separate": individual.tolist(),
        "sharedMean": float(shared),
        "cost": float(cost),
        "minUpper": float(upper),
        "minLower": float(min(best)),
        "weight": w,
        "witness": best.tolist(),
    }


def check():
    rng = np.random.default_rng(462901)
    binary = np.array(list(product([0.0, 1.0], repeat=8)))
    for i in range(256):
        a, b = rng.integers(-4, 5, size=(2, 2, 8)) / 16
        if i == 0:
            b[:] = 0
        if i == 1:
            b[0] = -b[1]
        out = bounds(a, b)
        gain = a.mean(1) + binary @ b.T / 8
        assert abs(out["sharedMean"] - gain.mean(1).max()) < 1e-15
        assert out["minLower"] <= gain.min(1).max() + 1e-15 <= out["minUpper"] + 2e-15
        cuts = {0.0, 1.0}
        for p, q in b.T:
            if p * q < 0:
                cuts.add(q / (q - p))
        brute = min((gain @ [w, 1 - w]).max() for w in cuts)
        assert abs(out["minUpper"] - brute) < 1e-15
    print("256 exhaustive fixtures passed")


def coefficients(doc, record, t):
    w = doc["prob"][t, ..., None]
    result = np.zeros((2, 2, 2, 256, 64))
    for seed in range(5):
        pred = fc.forecasts(doc, t, seed)
        assert fc.digest(pred) == record["hashes"][5 * t + seed]
        p = pred[:2, :1]
        c = pred[:2, 1:3]
        np.testing.assert_array_equal(c[0], c[1])
        a = (c - p) * (c + p)
        b = 2 * (p - c)
        assert abs((a + b) - ((1 - c) ** 2 - (1 - p) ** 2)).max() < 1e-15
        result += (np.stack([a, b]) * w).sum(-2) / 5
    return result


def report():
    assert fc.sha(SEAL) == LOCK
    seal = json.loads(SEAL.read_text())
    gemma, _ = fc.export.verify()
    pieces = []
    for i, record in enumerate(seal["predictions"]):
        d, f, cross, _ = fc.export.load(i)
        doc = fc.combine(d, f, cross, gemma[i])
        assert fc.digest(doc["prob"]) == record["prob"]
        pieces.append(np.stack([coefficients(doc, record, t) for t in range(2)]))
    x = np.concatenate([p.reshape(2, 2, 2, 2, 2, -1) for p in pieces], -1)
    assert x.shape == (2, 2, 2, 2, 2, 32768)
    rows = {}
    for t, s in enumerate(fc.SCHEDULES):
        for j, method in enumerate(fc.METHODS[1:3]):
            for e, env in enumerate(("usual", "shifted")):
                rows[f"{env}/{s}/{method}"] = bounds(*x[t, :, :, j, e])
    return {"run": 4629, "sealFile": LOCK, "models": fc.CANDIDATES[:2], "rows": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check()
    else:
        print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
