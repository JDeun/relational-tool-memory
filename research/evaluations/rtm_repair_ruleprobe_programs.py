"""Identify unordered candidate pairs and retain evidence by signed history.

The solver gets strings and the pairing of observations, never a task ID,
ground truth callback, answer key or the result of an unselected intervention.
"""

from collections import Counter
from itertools import permutations

import numpy as np


def predict(x):
    grid = np.array([list(map(int, s.split())) for s in x.split("|")], dtype=int)
    if grid.shape != (3, 3) or not ((grid >= 10) & (grid <= 99)).all():
        raise ValueError("Expected table of two-digit entries")
    rows = np.stack((grid, grid.T))
    lo, hi = rows.min(-1), rows.max(-1)
    a, b, c = np.moveaxis(rows, -1, 0)
    sums = a + b + c
    out = np.stack(
        [lo, hi, a, b, c, sums - lo - hi, sums, hi - lo, abs(a - c), (sums + 1) // 3],
        axis=1,
    )
    # 3-digit fields of the printed triple packed as a single integer
    return out[..., list(permutations(range(3)))].reshape(120, 3) @ np.array(
        [1000000, 1000, 1]
    )


def pack(y):
    parts = y.split()
    if len(parts) != 3 or any(len(x) != 3 or not x.isdecimal() for x in parts):
        raise ValueError("Invalid outcome")
    return int("".join(parts))


def discover(support):
    # [input, first/second returned value]
    if (
        support.shape != (2, 2, 2)
        or (support[:, 0, 0] != support[:, 1, 0]).any()
        or (support[:, 0, 1] == support[:, 1, 1]).any()
    ):
        raise ValueError("Expected two distinct outputs for each history")
    v = np.stack([predict(x) for x in support[:, 0, 0]], axis=1)
    a, b = np.array([[pack(y) for y in pair] for pair in support[:, :, 1]]).T
    keep = np.flatnonzero(np.all((v == a) | (v == b), axis=1))
    first = v[keep] == a
    left, right = np.nonzero(np.all(first[:, None] != first[None, :], axis=2))
    if not len(left):
        raise ValueError("No compatible pair in prior history")
    return np.stack((keep[left], keep[right]), -1), np.where(first[left], 1, -1)


def conflicts(pairs, candidates):
    def cost(x):
        result = np.sort(predict(x)[pairs], axis=-1)
        return sum(n * n for n in Counter(map(tuple, result)).values())

    return np.array([cost(x) for x in candidates])


def evidence(pairs, polarity, probe, observation, requests):
    # Unnormalised weights, in fifths. A tie provides no alignment evidence.
    likelihood = np.full(len(pairs), 5)
    if probe is not None:
        out = predict(probe)[pairs]
        reply = [pack(y) for y in observation]
        likelihood = 4 * (out == reply).all(-1) + (out == reply[::-1]).all(-1)
    agrees = (polarity[:, 0] > 0).astype(int) * 2 + (polarity[:, 1] > 0)
    bucket = np.eye(4, dtype=int)[agrees]
    votes = np.stack([predict(x)[pairs] == pack(y) for x, y in requests])
    return np.einsum("qka,k,kh->qha", votes, likelihood, bucket), np.count_nonzero(
        likelihood
    )


def combine(mass, sign):
    # Four buckets represent which observation each rule calls A on x0 and x1.
    pos = 2 * (sign[:, 0] > 0).astype(int) + (sign[:, 1] > 0)
    a, b = (mass.sum(1) + 6 * mass[np.arange(len(pos)), pos]).T
    return np.divide(a - b, a + b, out=np.zeros(len(pos)), where=a + b > 0)
