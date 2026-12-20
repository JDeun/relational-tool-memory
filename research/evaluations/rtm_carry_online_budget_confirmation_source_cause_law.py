"""R5668. Predict the next pair of causes from 16 verified historical pairs."""

from math import comb, factorial

import numpy as np

HISTORIES = 16
ROWS = comb(HISTORIES + 3, 3)
_FACTORIAL = np.array([factorial(k) for k in range(HISTORIES + 1)], dtype=np.int64)


def grid():
    """Lexicographic counts of the (00, 01, 10, 11) cells."""
    return np.array(
        [
            (a, b, c, HISTORIES - a - b - c)
            for a in range(HISTORIES + 1)
            for b in range(HISTORIES - a + 1)
            for c in range(HISTORIES - a - b + 1)
        ],
        dtype=np.int64,
    )


def worlds(ms, tv):
    """Cell probabilities with mismatch rate outermost and cause mix innermost."""
    ms, tv = np.asarray(ms, dtype=np.float64), np.asarray(tv, dtype=np.float64)
    if (
        ms.ndim != 1
        or not len(ms)
        or tv.ndim != 2
        or tv.shape[1] != 2
        or not len(tv)
        or any(not ((0 <= x) & (x <= 1)).all() for x in (ms, tv))
    ):
        raise ValueError(
            "Expected mismatch probabilities and pairs of conditional probabilities"
        )
    m = ms[:, None]
    t, v = tv.T
    return np.stack(
        ((1 - m) * (1 - v), m * (1 - t), m * t, (1 - m) * v), axis=-1
    ).reshape(-1, 4)


def _inputs(counts, w):
    counts = np.asarray(counts)
    w = np.asarray(w, dtype=np.float64)
    if (
        counts.shape != (ROWS, 4)
        or counts.dtype.kind not in "iu"
        or not ((counts >= 0) & (counts <= HISTORIES)).all()
        or not (counts.sum(1) == HISTORIES).all()
        or len(np.unique(counts, axis=0)) != ROWS
        or w.ndim != 2
        or w.shape[1] != 4
        or not len(w)
        or not ((w >= 0) & (w <= 1)).all()
        or not (np.abs(w.sum(1) - 1) <= 1e-12).all()
    ):
        raise ValueError(
            "Expected each 16-history count row once and four probabilities per world"
        )
    return counts.astype(np.int64, copy=False), w


def likelihood(counts, w):
    """P(counts | world), checked against the binomial law of XOR mismatches."""
    counts, w = _inputs(counts, w)
    coeff = _FACTORIAL[HISTORIES] // _FACTORIAL[counts].prod(1)
    probs = coeff * (w[:, None, :] ** counts).prod(-1)
    np.testing.assert_allclose(probs.sum(1), 1, rtol=0, atol=1e-12)
    mismatch = counts[:, 1] + counts[:, 2]
    reduced = np.zeros((HISTORIES + 1, len(w)))
    np.add.at(reduced, mismatch, probs.T)
    k = np.arange(HISTORIES + 1)
    m = w[:, 1:3].sum(1, keepdims=True)
    choose = np.array([comb(HISTORIES, int(i)) for i in k])
    expected = choose * m**k * (1 - m) ** (HISTORIES - k)
    np.testing.assert_allclose(reduced.T, expected, rtol=0, atol=1e-12)
    return probs


def conditional(counts, w, probs):
    """Return joint, full and mismatch-only predictions under one uniform prior."""
    counts, w = _inputs(counts, w)
    probs = np.asarray(probs, dtype=np.float64)
    if (
        probs.shape != (len(w), ROWS)
        or not (probs >= 0).all()
        or not np.allclose(probs, likelihood(counts, w), rtol=1e-12, atol=0)
    ):
        raise ValueError(
            "Likelihoods must match the supplied counts and training worlds"
        )
    joint = (probs.T @ w) / len(w)
    mass = joint.sum(1, keepdims=True)
    if not (mass > 0).all():
        raise ValueError(
            "Every history needs positive probability in the training mixture"
        )
    full = joint / mass
    # Marginalize before conditioning so each row keeps its history probability.
    mismatch = counts[:, 1] + counts[:, 2]
    pooled = np.zeros((HISTORIES + 1, 4))
    np.add.at(pooled, mismatch, joint)
    marginal = (pooled / pooled.sum(1, keepdims=True))[mismatch]
    return joint, full, marginal
