"""Exact bridge for fixed sparse output columns and downstream RMS-normalized rows.

No model, prompt or saved activations. Only the compressed path runs at sealing.
"""

import hashlib
import json
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np


def sign(v):
    return int(v > 0) - int(v < 0)


def inputs():
    return product(range(-3, 4), range(-3, 4), range(4), range(4))


def scalar(x, z, a, *, fixed=False):
    # G=2, D' x=x-z, A D=[1,-1], D' w=0.
    square = x * x + z * z
    if not fixed:
        square += 2 * a * (x - z) + 2 * a * a
    return Fraction(2 * (max(x + a, 0) ** 2 + max(z - a, 0) ** 2), square + 2)


def toy(x, z, lo, hi):
    return [
        sign(scalar(x, z, hi, fixed=f) - scalar(x, z, lo, fixed=f))
        for f in (False, True)
    ]


def sample():
    rng = np.random.default_rng(991003)
    h, k, m, n = 3072, 64, 32, 8
    x = rng.standard_normal((n, h))
    d = rng.standard_normal((h, k)) / np.sqrt(h)
    a = rng.standard_normal((m, h)) / np.sqrt(h)
    w = rng.standard_normal(h) / np.sqrt(h)
    c = rng.standard_normal(m) / np.sqrt(m)
    b = rng.standard_normal(m)
    acts = np.maximum(0.0, rng.standard_normal((n, 2, k))) ** 2
    return x, d, a, w, c, b, acts


def fixed(d, a, w):
    return d.T @ d, a @ d, d.T @ w, d.shape[0]


def context(x, d, a):
    return x @ d, x @ a.T, (x * x).sum(-1, keepdims=True)


def compressed(bank, profile, c, b, acts, eps):
    """Return one score per activation vector, omitting only the shared x @ w."""
    gram, ad, dw, h = bank
    dx, ax, xx = profile
    if eps <= 0 or acts.ndim != 3 or len(acts) != len(dx):
        raise ValueError("Invalid paired inputs")
    square = xx + (acts * (2 * dx[:, None, :] + acts @ gram)).sum(-1)
    if not np.isfinite(square).all() or (square < 0).any():
        raise ArithmeticError("Unstable residual norm")
    u = (ax[:, None, :] + acts @ ad.T) / np.sqrt(square[..., None] / h + eps)
    result = acts @ dw + np.maximum(u + b, 0.0) ** 2 @ c
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite read")
    return result


def digest(arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(array.astype("<f8", copy=False).tobytes())
    return h.hexdigest()


def seal():
    arrays = sample()
    x, d, a, w, c, b, acts = arrays
    pair = compressed(fixed(d, a, w), context(x, d, a), c, b, acts, 1e-5)
    diff = pair[:, 1] - pair[:, 0]
    return {
        "seed": 991003,
        "numpy": np.__version__,
        "sha256": digest(arrays),
        "signs": [toy(*row) for row in inputs()],
        "delta": diff.tolist(),
        "direction": [sign(v) for v in diff],
    }


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as f:
        json.dump(seal(), f, allow_nan=False, sort_keys=True, separators=(",", ":"))
        f.write("\n")
