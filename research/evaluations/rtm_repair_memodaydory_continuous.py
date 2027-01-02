"""Extrema of the one-parameter report gain before a norm-limited write."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_mistake_prepare import TRAIN, design, targets
from rtm_repair_memodaydory_refit import META as PRIOR

META = {
    "registration": "9b1a2b41be3a9f5319f3e01cf021a5f6e8c40c81",
    "training": PRIOR["training"],
    "budget": PRIOR["budget"],
    "refit": "2e327a92f093a8e27a6fdc0078643b7273ada2fdc0407f684f85b200d7d004dd",
    "paths": PRIOR["paths"],
    "trainingOnly": True,
}


def extrema(base, g, v, w, radius):
    """Return the smallest and largest scores and the scores at 0 and 1."""
    if (
        v.ndim != 1
        or not len(v)
        or g.shape != v.shape
        or w.shape != v.shape
        or not np.isfinite([base, radius]).all()
        or radius <= 0
        or not np.isfinite([g, v, w]).all()
    ):
        raise ValueError("Invalid projection inputs")
    v, w, g = (a.astype(float) for a in (v, w, g))
    a, b, c = float(w @ w), float(v @ w), float(v @ v)
    p, q = float(g @ w), float(g @ v)
    points = [0.0, 1.0]
    if a > 0:
        offset = c - radius**2
        disc = b * b - a * offset
        # A repeated root is safe to evaluate even when just outside the ball.
        if disc >= -1e-14 * max(1.0, b * b, abs(a * offset)):
            z = -b - math.copysign(math.sqrt(max(disc, 0.0)), b)
            if z:
                points.extend((z / a, offset / z))
            else:
                points.append(-b / a)
        slope = p * b - q * a
        if slope:
            points.append((q * b - p * c) / slope)

    def score(alpha):
        move = v + alpha * w
        scale = radius / max(radius, np.linalg.norm(move))
        return base + float(g @ move) * scale

    values = [score(s) for s in points if 0 <= s <= 1]
    return min(values), max(values), values[0], values[1]


def predict(raw, group, prior):
    x, z, base, jac, h = (
        np.asarray(raw[k], float) for k in ("x", "z", "base", "pre", "norm")
    )
    d = jac.shape[1]
    if (
        group.shape != (64,)
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
        or x.shape != (64, 2 * d + 1)
        or z.shape != x.shape
        or h.shape != (64,)
        or (h <= 0).any()
    ):
        raise ValueError("Incomplete training panel")
    out = np.full((4, 3, 64), np.nan)
    for k in range(8):
        train = group != k
        j = jac @ prior["basis"][k].T
        sigma = np.linalg.norm(j[train]) / math.sqrt(train.sum())
        for path, f in enumerate((x, z, x)):
            g = j / sigma if path == 2 else np.ones((64, 1))
            weights = f[train].T @ prior["coef"][k, path, 0, :, : g.shape[1]]
            for i in np.flatnonzero(~train):
                v = f[i, :d] @ weights[:d] + f[i, -1] * weights[-1]
                w = f[i, d:-1] @ weights[d:-1]
                out[:, path, i] = extrema(base[i], g[i], v, w, 0.05 * h[i] * sigma)
    if not np.isfinite(out).all():
        raise ArithmeticError("Missing or nonfinite score")
    return dict(zip(("minimum", "maximum", "zero", "one"), out, strict=True))


def evaluate(y, arrays, lower, upper):
    pos = y[None]
    endpoints = ((arrays["zero"] > 0) == pos) | ((arrays["one"] > 0) == pos)

    def possible(lo, hi):
        return np.where(pos, hi > 0, lo <= 0)

    polynomial = possible(arrays["minimum"], arrays["maximum"])
    certain = possible(upper[0], lower[1])
    optimistic = possible(lower[0], upper[1])
    if (
        (certain & ~polynomial) | (endpoints & ~polynomial) | (polynomial & ~optimistic)
    ).any():
        raise ArithmeticError("Inconsistent interval verdict")
    return {
        "paths": META["paths"],
        "endpointHits": endpoints.sum(1).tolist(),
        "continuousHits": polynomial.sum(1).tolist(),
        "gridLowerHits": certain.sum(1).tolist(),
        "gridUpperHits": optimistic.sum(1).tolist(),
        "uncertain": (optimistic != certain).sum(1).tolist(),
        "newHits": (polynomial & ~endpoints).sum(1).tolist(),
        "belowRefit": bool(optimistic[2].sum() < 50),
        "maxChangeOutsideEndpoints": np.maximum(
            arrays["maximum"] - np.maximum(arrays["one"], arrays["zero"]),
            np.minimum(arrays["one"], arrays["zero"]) - arrays["minimum"],
        )
        .max(1)
        .tolist(),
    }


def run(command, folder, digest=None):
    raw = io.load(folder / "train.json", META["training"])
    prior = io.load(folder / "budget.json", META["budget"])
    group = np.repeat(design(TRAIN)[1].ravel() // 4, 2)
    path = folder / "continuous.json"
    if command == "freeze":
        io.save(
            path, META, predict(raw, group, {k: prior[k] for k in ("basis", "coef")})
        )
        return
    if command != "verify" or not digest:
        raise ValueError("A frozen range archive is required")
    from rtm_repair_memodaydory_continuouscheck import verify

    arrays = io.load(path, digest)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Different training inputs")
    check, lower, upper = verify(raw, group, prior, arrays)
    earlier = io.load(folder / "refit.json", META["refit"])["scores"]
    for i, name in enumerate(("one", "zero")):
        np.testing.assert_allclose(arrays[name], earlier[:, i], atol=1e-9, rtol=0)
        np.testing.assert_array_equal(arrays[name] > 0, earlier[:, i] > 0)
    if not check["reproduced"]:
        raise ArithmeticError("Failed grid check")
    return {
        "seal": digest,
        "audit": check,
        "result": evaluate(targets(TRAIN)[0].ravel(), arrays, lower, upper),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("seal", nargs="?")
    a = p.parse_args()
    result = run(a.command, a.folder, a.seal)
    if result is not None:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
