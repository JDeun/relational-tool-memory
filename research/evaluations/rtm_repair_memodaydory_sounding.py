"""SOUNDING. Retrieve arbitrary historical bits with a fixed GDP output axis.

The key and value of one future update identify a coordinate. All reads
branch from the same prefix. This concerns exact, unrestricted GDP histories
only, without any claim about Dory reachability or incremental memory.
"""

import json
import math
from fractions import Fraction

import numpy as np

A, T = Fraction(3, 100), Fraction(1, 10)
BETA, DECAY = Fraction(4, 5), Fraction(19, 20)
SEED = 993501


def certificate(d, f):
    """Use rationals to certify strict separation and inverse-write feasibility."""
    if d < 2 or f < 2:
        raise ValueError("Need an orthogonal key and a hidden coordinate")
    tokens = (d + 2) // 3
    plus = 1 + T**2 + (f - 2) * A**2
    minus = plus + 4 * A**2
    top = BETA * T
    hi, lo = (float(top) / math.sqrt(x) for x in (plus, minus))
    c = Fraction(f"{(hi + lo) / 2:.10f}")
    left = top**2 - c**2 * plus
    right = c**2 * minus - top**2
    norm2 = (c**2 + (f - 1) * A**2) / DECAY ** (2 * tokens)
    slack = BETA**2 - norm2
    if min(c, left, right, slack) <= 0:
        raise ArithmeticError("Strict sign or reachability certificate failed")
    return {
        "d": d,
        "f": f,
        "historyBits": d * (f - 1),
        "writeTokens": tokens,
        "initialNoops": tokens * 3 - d,
        "a": float(A),
        "t": float(T),
        "beta": float(BETA),
        "decay": float(DECAY),
        "c": float(c),
        "cFraction": str(c),
        "positiveSquaredSlack": str(left),
        "negativeSquaredSlack": str(right),
        "reachabilitySquaredSlack": str(slack),
        "positiveScore": hi - float(c),
        "negativeScore": lo - float(c),
        "maxInverseDecay": float(DECAY**-tokens),
        "maxWriteNorm": math.sqrt(norm2),
        "maxInverseFactor": 1 / math.sqrt(slack),
        "maxValueNorm": math.sqrt(norm2 / slack),
    }


def _update(state, key, value, mode):
    """One full materialized GDP step, including the two KEEL controls."""
    scalar = state.dtype.type
    r = value - key @ state
    if mode == "soft":
        r /= np.sqrt(scalar(1) + r @ r)
    elif mode == "projected":
        r[0] /= np.sqrt(scalar(1) + r[0] * r[0])
    elif mode != "fixed":
        raise ValueError(mode)
    state += scalar(float(BETA)) * np.outer(key, r)


def write(signs, dtype):
    """Start from zero, ending immediately after the query token's decay."""
    signs = np.asarray(signs)
    if signs.ndim != 2 or not np.isin(signs, [-1, 1]).all():
        raise ValueError("Expected a matrix of signs")
    d, hidden = signs.shape
    f = hidden + 1
    cert = certificate(d, f)
    target = np.empty((d, f), dtype=dtype)
    target[:, 0] = -cert["c"]
    target[:, 1:] = signs * cert["a"]
    keys = np.eye(d, dtype=dtype)
    zero = np.zeros(f, dtype=dtype)
    state = np.zeros_like(target)
    decay, beta = dtype(cert["decay"]), dtype(cert["beta"])
    for token in range(cert["writeTokens"]):
        state *= decay
        for step in range(3):
            i = token * 3 + step - cert["initialNoops"]
            if i < 0:
                _update(state, keys[0], zero, "soft")
                continue
            remaining = cert["writeTokens"] - token
            b = target[i] / dtype(cert["decay"] ** remaining)
            v = b / np.sqrt(beta * beta - b @ b)
            _update(state, keys[i], v, "soft")
    state *= decay
    if not np.isfinite(state).all():
        raise ArithmeticError("Nonfinite written state")
    return state, float(np.max(np.abs(state - target)))


def read(state, mode="soft"):
    """Fork the prefix for each probe. The readout axis is always e0."""
    d, f = state.shape
    cert = certificate(d, f)
    keys = np.eye(d, dtype=state.dtype)
    axis = np.eye(f, dtype=state.dtype)[0]
    zero = np.zeros(f, dtype=state.dtype)
    scores = np.empty((d, f - 1), dtype=state.dtype)
    for i, key in enumerate(keys):
        other = keys[(i + 1) % d]
        for j in range(1, f):
            trial = state.copy()
            v = zero.copy()
            v[0] = cert["t"] - cert["c"]
            v[j] = cert["a"]
            _update(trial, key, v, mode)
            _update(trial, other, zero, mode)
            _update(trial, other, zero, mode)
            scores[i, j - 1] = key @ trial @ axis
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite readout")
    return scores


def evaluate(patterns, dtype):
    results = {}
    extremes = {}
    for name, signs in patterns.items():
        state, error = write(signs, dtype)
        scores = read(state)
        margin = scores * signs
        results[name] = {
            "maxStateAbsError": error,
            "minSignedMargin": float(np.min(margin)),
            "reads": int(margin.size),
            "signErrors": int((margin <= 0).sum()),
        }
        if name in ("positive", "negative"):
            extremes[name] = state
    controls = {}
    for mode in ("fixed", "projected"):
        pos = read(extremes["positive"], mode)
        neg = read(extremes["negative"], mode)
        controls[mode] = {
            "distinguishesExtremes": bool(np.any(pos != neg)),
            "maxAbsDifference": float(np.max(np.abs(pos - neg))),
            "signDifferences": int(np.sum(np.sign(pos) != np.sign(neg))),
            "pairs": int(pos.size),
        }
    rows = results.values()
    return {
        "patterns": results,
        "controls": controls,
        "maxStateAbsError": max(r["maxStateAbsError"] for r in rows),
        "minSignedMargin": min(r["minSignedMargin"] for r in rows),
        "reads": sum(r["reads"] for r in rows),
        "signErrors": sum(r["signErrors"] for r in rows),
    }


def main():
    d, f = 64, 32
    shape = d, f - 1
    rng = np.random.Generator(np.random.PCG64(SEED))
    patterns = {
        "positive": np.ones(shape, dtype=int),
        "negative": -np.ones(shape, dtype=int),
        "checkerboard": 1 - 2 * (np.indices(shape).sum(axis=0) % 2),
        "pcg64": 2 * rng.integers(0, 2, size=shape) - 1,
    }
    runs = {dt.__name__: evaluate(patterns, dt) for dt in (np.float64, np.float32)}
    result = {
        "seed": SEED,
        "certificate": certificate(d, f),
        "runs": runs,
        "reads": sum(run["reads"] for run in runs.values()),
        "signErrors": sum(run["signErrors"] for run in runs.values()),
    }
    print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
