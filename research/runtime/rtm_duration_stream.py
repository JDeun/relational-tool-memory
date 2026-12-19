"""Carry completed-history evidence into the next duration prior."""

import numpy as np


def advance(prior, evidence, reset=0.1):
    if not (
        0 <= reset <= 1
        and np.isfinite(evidence).all()
        and ((prior > 0) & (prior < 1)).all()
    ):
        raise ValueError("Need a finite observation and an interior prior")
    odds = np.log(prior) - np.log1p(-prior) + evidence
    return (1 - reset) * np.exp(-np.logaddexp(0.0, -odds)) + 0.5 * reset


def replay(r):
    if r.ndim < 1 or r.shape[-1] < 2 or not np.isfinite(r).all() or r.dtype.kind != "f":
        raise ValueError("Expected a finite series")
    half = np.full_like(r, 0.5)
    decay = half.copy()
    for i in range(1, r.shape[-1]):
        decay[..., i] = advance(decay[..., i - 1], r[..., i - 1])
    past = np.zeros_like(r)
    past[..., 1:] = np.cumsum(r[..., :-1], axis=-1)
    prev = np.zeros_like(r)
    prev[..., 1:] = r[..., :-1]
    weights = np.stack(
        [
            decay,
            half,
            np.exp(-np.logaddexp(0.0, -past)),
            np.exp(-np.logaddexp(0.0, -prev)),
            half * 0,
            half * 2,
        ]
    )
    normal = np.logaddexp(0.0, r) - np.log(2.0)
    # Compute predictive log densities using odds before seeing r.
    raw = np.stack(
        [
            np.logaddexp(np.log1p(-decay), np.log(decay) + r),
            normal,
            np.logaddexp(0.0, past + r) - np.logaddexp(0.0, past),
            np.logaddexp(0.0, prev + r) - np.logaddexp(0.0, prev),
            half * 0,
            r,
        ]
    )
    return weights, raw - normal
