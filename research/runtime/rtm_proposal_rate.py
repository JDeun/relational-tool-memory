"""Estimate the next cohort's corruption rate from past proposed changes only."""

import numpy as np


def estimate(proposals, a, b):
    if not 0 <= a <= 1 or not 0 <= b <= 1:
        raise ValueError("Invalid proposal probabilities")
    p = np.asarray(proposals, dtype=float)
    if p.ndim != 2 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Expected a matrix of observed proposal fractions")
    prior = np.zeros_like(p)
    if b > a:
        for i in range(1, p.shape[1]):
            prior[:, i] = (p[:, max(0, i - 4) : i].mean(1) - a) / (b - a)
    return prior.clip(0, 1)


def select(rate, performance):
    stats = np.asarray(performance, dtype=float)
    if stats.shape != (2, 2) or not ((stats >= 0) & (stats <= 1)).all():
        raise ValueError("Expected two pairs of false and correct repair rates")
    r = np.asarray(rate, dtype=float)[..., None]
    if not ((r >= 0) & (r <= 1)).all():
        raise ValueError("Invalid estimated frequency")
    gains = r * stats[:, 1] - (1 - r) * stats[:, 0]
    return np.concatenate([np.zeros_like(r), gains], axis=-1).argmax(axis=-1)
