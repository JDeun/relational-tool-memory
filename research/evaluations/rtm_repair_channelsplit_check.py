"""R7179. Independent channel gate and exact Shapley counts on one panel."""

from math import factorial, fsum

import numpy as np


def _vote(x):
    return np.where(np.abs(x) <= 1e-12, 0, np.sign(x)).astype(np.int64)


def _subsets(parts, truth):
    """Use bit i for block i and sum doubled scores before attribution."""
    votes = np.zeros((32, len(truth)), dtype=np.int64)
    for mask in range(1, 32):
        terms = parts[[i for i in range(5) if mask & (1 << i)]]
        logit = np.array([fsum(row) for row in terms.T])
        votes[mask] = _vote(np.tanh(logit / 2))
    points = len(truth) + votes @ truth

    # Each subset of k predecessors has weight k! (4-k)! / 5!.
    credit = np.zeros(5, dtype=np.int64)
    for i in range(5):
        bit = 1 << i
        for mask in range(32):
            if mask & bit:
                continue
            k = mask.bit_count()
            credit[i] += (
                factorial(k) * factorial(4 - k) * (points[mask | bit] - points[mask])
            )
    return votes[-1], points / 256, credit / (256 * factorial(5))


def totals(parts, text, u, index):
    """Compare both fixed readers and both gates on 128 requests."""
    for values, shape in ((parts, (5, 128)), (text, (4, 128)), (u, (128,))):
        if (
            values.shape != shape
            or values.dtype != np.float64
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Expected finite float64 array of shape {shape}")
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid operation, language or side")
    group, language, side = index.astype(np.int64).T
    if not (np.bincount(2 * group + language, minlength=16) == 8).all():
        raise ValueError("Expected eight requests per operation and language")

    truth = 1 - 2 * side
    old = _vote(u)
    learned, subset, credit = _subsets(parts, truth)
    close = np.abs(_vote(text).sum(0)) < 2
    votes = np.stack(
        (old, learned, np.where(close, learned, old), np.where(close, old, learned))
    )
    points = 1 + votes * truth
    gaps = points[2] - points[[0, 1, 3]]
    delta = gaps.sum(1)
    leave = np.stack([gaps[:, group != g].sum(1) for g in range(8)])
    cells = np.array(
        [
            [
                mask.sum(),
                (old[mask] != learned[mask]).sum(),
                (points[0, mask] - points[1, mask]).sum(),
            ]
            for mask in (close, ~close)
        ],
        dtype=np.int64,
    )
    return {
        "mean": points.sum(1) / 256,
        "delta": delta / 256,
        "leave": leave / 224,
        "accepted": (100 * delta >= 256) & (leave > 0).all(0),
        "subset": subset,
        "credit": credit,
        "cells": cells,
    }
