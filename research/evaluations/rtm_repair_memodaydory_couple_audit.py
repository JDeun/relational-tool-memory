"""Use explicit residual vectors to audit the sealed synthetic bridge."""

import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_couple import digest, sample


def exact(x, z, activation, freeze):
    v = (x + activation, z - activation)
    denom = Fraction(sum(t * t for t in ((x, z) if freeze else v)), 2) + 1
    return sum(v) + sum(Fraction(t * t, 1) / denom for t in v if t > 0)


def reference(x, d, a, w, c, b, acts, eps):
    residual = x[:, None, :] + acts @ d.T
    rms = np.sqrt(np.mean(residual * residual, axis=-1, keepdims=True) + eps)
    projected = residual / rms @ a.T + b
    return residual @ w + np.maximum(0.0, projected) ** 2 @ c


def counts(h, k, m):
    if any(type(v) is not int or v <= 0 for v in (h, k, m)):
        raise ValueError("Need positive tensor extents")
    # Both include a precombined linear coefficient and final gated read.
    full = h * (k + m + 1)
    overhead = k * k + m * k
    step = overhead + k
    return {
        "persistentExtra": overhead,
        "valuesPerContext": k + m + 1,
        "oncePerContext": full,
        "prepareSharedMatrices": h * overhead,
        "nativePerState": full,
        "foldedPerState": step,
        "commonPerStateRead": k + m,
        "pairNative": 2 * full,
        "pairFolded": full + 2 * step,
        "pairBreakEvenContexts": (
            h * overhead // (full - 2 * step) + 1 if full > 2 * step else None
        ),
    }


def audit(result):
    hist = Counter()
    frozen = Counter()
    incorrect = 0
    witnesses = {}
    rows = list(product(range(-3, 4), range(-3, 4), range(4), range(4)))
    for row, decisions in zip(rows, result["signs"], strict=True):
        x, z, i, j = row
        expected = []
        for f in (False, True):
            diff = exact(x, z, j, f) - exact(x, z, i, f)
            expected.append((diff > 0) - (diff < 0))
        if (
            type(decisions) is not list
            or any(type(s) is not int for s in decisions)
            or expected != decisions
        ):
            raise ValueError("Rational sign mismatch")
        s, freeze = expected
        hist[str(s)] += 1
        frozen[f"{s}/{freeze}"] += 1
        incorrect += s != freeze
        if s != freeze:
            witnesses.setdefault(f"{s}/{freeze}", list(row))
    arrays = sample()
    if result["seed"] != 991003 or digest(arrays) != result["sha256"]:
        raise ValueError("Wrong synthetic draw")
    full = reference(*arrays, 1e-5)
    ref = full[:, 1] - full[:, 0]
    diff = np.array(result["delta"])
    if diff.shape != ref.shape or not np.array_equal(
        np.sign(diff), result["direction"]
    ):
        raise ValueError("Malformed predictions")
    err = float(np.max(np.abs(ref - diff)))
    matches = int(np.count_nonzero(np.sign(ref) == np.sign(diff)))
    return {
        "cases": len(rows),
        "exact": dict(hist),
        "frozenVsExactRows": incorrect,
        "jointExactThenFixed": dict(frozen),
        "examples": witnesses,
        "affineTies": len(rows),
        "densePairs": len(ref),
        "maxError": err,
        "signAgreements": matches,
        "passed": err <= 1e-9 and matches == len(ref),
        "cost": counts(3072, 64, 32),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
