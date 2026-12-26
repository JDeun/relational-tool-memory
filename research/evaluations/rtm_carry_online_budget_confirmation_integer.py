"""R5486. Exact integer certificate for bounded fixed mixtures on cached R5264."""

import argparse
import json
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import floor
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_paths as cache

REG = "ca1580b1b28b8f7beb0f83d2115fa9451c7653bb"
ROOT = cache.ROOT
PRIOR = ROOT / "rtm-autoresearch-5485-confirmation-bound.json"
LOCK = "30ef998f84adaac1d5486d725240e5e00e77e1ec74991d455681b548a4fcd99a"
ARCHIVE = "88e11f48aba32d7dcf3cd8fe0e255337a0ce81fec9a6df08f7f51288cfa35051"
DEST = ROOT / "rtm-autoresearch-5486-confirmation-integer.json"
Q = 1 << 30
T = 1 << 20
N = 5 * 4 * 4 * 256 * 64
TARGET = Fraction("39.24562571581676") / 10**6
VERTICES = list(product((0, 2), (-2, 2), (-2, 2)))


def quantize(a):
    if a.dtype.kind != "f" or a.dtype.itemsize > 8 or not ((a >= 0) & (a <= 1)).all():
        raise ValueError("Expected binary probabilities")
    return np.ldexp(a.astype(np.float64), 30).astype(np.int64)


def totals(p, o, x, m, y, mass, weight, theta):
    if (
        not np.isin(y, [0, 1]).all()
        or len(theta) != 3
        or any(abs(z) > 2 * T for z in theta)
    ):
        raise ValueError("Invalid labels or tangent point")
    # Each difference is at most Q. The largest fixed-width intermediate
    # is the mass product (<=2*Q**2). Projected displacements are <=12*Q*T.
    p, o, x, m, mass, weight = map(quantize, (p, o, x, m, mass, weight))
    y = y.astype(np.int64) * Q
    w = (weight * (mass[0] + mass[1])).astype(object)
    base = ((p - y).astype(object) ** 2 * w).sum()
    a, b, c = o - p, x - o, m - o
    dot = a * theta[0] + b * theta[1] + c * theta[2]
    ans = []
    for v in VERTICES:
        step = a * v[0] + b * v[1] + c * v[2]
        err = (np.clip(p + step, 0, Q) - y).astype(object)
        shift = (step * T - dot).astype(object)
        # The loss and tangent slack use unbounded Python integers.
        numerator = base * T * T + (w * (shift * shift - (err * err) * (T * T))).sum()
        if type(numerator) is not int:
            raise ArithmeticError("Fixed-width sum")
        ans.append(numerator)
    return ans


def certify(sums, n):
    quantized = Fraction(max(sums), N * Q**4 * T**2)
    allowance = Fraction(n * 60, Q * N)
    upper = quantized + allowance
    return {
        "numerators": sums,
        "denominator": N * Q**4 * T**2,
        "quantized": str(quantized),
        "allowance": str(allowance),
        "upper": str(upper),
        "below": upper < TARGET,
        "scaledUpper": float(upper * 10**6),
        "rows": n,
    }


def report(root):
    assert sha256(PRIOR.read_bytes()).hexdigest() == LOCK
    assert sha256(cache.DEST.read_bytes()).hexdigest() == ARCHIVE
    prior = json.loads(PRIOR.read_text())
    meta = json.loads(cache.DEST.read_text())
    assert meta["readouts"] == ["internal", "off", "direct2"]
    assert prior["low"] == [0, -2, -2] and prior["high"] == [2, 2, 2]

    def load(name):
        return cache.read(root, meta["manifest"], name + ".npz")

    theta = [[floor(T * v) for v in item["theta"]] for item in prior["results"]]
    sums = [[0] * 8 for _ in range(2)]
    n = 0
    for i in range(4):
        y = load(f"labels{i}")["y"]
        for t in range(2):
            data = load(f"paths{i}-{t}")
            h, _, k = data["index"]
            assert data["pred"].shape == (2, 5, 3, 3, len(k))
            assert data["mass"].shape == (5, 2, len(k), 3)
            n += 15 * len(k)
            for j in range(2):
                m, o, x = data["pred"][j].transpose(2, 0, 1, 3)
                num = totals(
                    data["first"],
                    o,
                    x,
                    m,
                    y[h, k],
                    data["mass"].transpose(1, 0, 3, 2),
                    data["weight"],
                    theta[j],
                )
                sums[j] = [a + b for a, b in zip(sums[j], num, strict=True)]
            print(i, t, n, flush=True)
    assert all(n == r["rows"] for r in prior["results"])
    return {
        "run": 5486,
        "registration": REG,
        "source": "R5264 only",
        "prior": LOCK,
        "manifest": ARCHIVE,
        "Q": Q,
        "T": T,
        "normalizer": N,
        "target": str(TARGET),
        "arms": meta["arms"],
        "vertices": VERTICES,
        "tangentNumerators": theta,
        "results": [certify(v, n) for v in sums],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    doc = report(parser.parse_args().root)
    cache.write(DEST, doc)
    print([(v["scaledUpper"], v["below"]) for v in doc["results"]])
