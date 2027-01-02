"""Audit four timed readers on the same 32 batches of eight requests."""

from math import fsum

import numpy as np

SEED = 868801
_MIB = 1 << 20


def _inputs(raw, expected, target):
    time = np.asarray(raw["time"])
    if (
        time.shape != (32, 4, 4)
        or time.dtype != np.float64
        or not np.isfinite(time).all()
        or (time < 0).any()
        or (time[..., 0] == 0).any()
        or (time[..., 2] > time[..., 3]).any()
    ):
        raise ValueError("Invalid wall, CPU or CUDA measurements")
    pred, expected, target = map(np.asarray, (raw["timedPred"], expected, target))
    for days, shape in ((pred, (32, 4, 8)), (expected, (4, 256)), (target, (256,))):
        if (
            days.shape != shape
            or days.dtype != np.int64
            or days.min() < 0
            or days.max() > 7
        ):
            raise ValueError("Expected int64 day codes in [0, 7]")
    return time, pred, expected, target


def summarize(raw, expected, target):
    """Count timed answers and compare elapsed totals on paired bootstrap draws."""
    time, pred, expected, target = _inputs(raw, expected, target)
    answers = pred.swapaxes(0, 1).reshape(4, 256)
    hits = np.count_nonzero(answers == target, axis=1)
    wall = time[..., 0]
    elapsed = wall.sum(axis=0)
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    totals = wall[draws].sum(axis=1)
    ratio = totals[:, :1] / totals[:, 1:]
    return {
        "hits": hits,
        "mismatch": np.count_nonzero(answers != expected, axis=1),
        "wallMs": elapsed,
        "cpuMs": time[..., 1].sum(axis=0) / 256,
        "batchMs": np.quantile(wall, [0.5, 0.95], axis=0).T,
        "correctPerSecond": 1000 * hits / elapsed,
        "incrementMiB": time[..., 2].max(axis=0) / _MIB,
        "peakMiB": time[..., 3].max(axis=0) / _MIB,
        "interval": np.quantile(ratio, [0.025, 0.975], axis=0).T,
    }


def recount(raw, expected, target):
    """Replay each request in arrival order and weight batches by multiplicity."""
    time, pred, expected, target = _inputs(raw, expected, target)
    hits = np.zeros(4, dtype=np.int64)
    mismatch = np.zeros_like(hits)
    for j, day in enumerate(target):
        batch, pos = divmod(j, 8)
        actual = pred[batch, :, pos]
        hits += actual == day
        mismatch += actual != expected[:, j]

    wall, cpu, extra, peak = time.transpose(2, 1, 0)
    elapsed = np.array([fsum(row) for row in wall])
    rng = np.random.default_rng(SEED)
    frequency = np.stack(
        [np.bincount(row, minlength=32) for row in rng.integers(32, size=(4096, 32))]
    )
    totals = wall @ frequency.T
    return {
        "hits": hits,
        "mismatch": mismatch,
        "wallMs": elapsed,
        "cpuMs": cpu.mean(axis=1) / 8,
        "batchMs": np.percentile(wall, [50, 95], axis=1).T,
        "correctPerSecond": hits / (elapsed / 1000),
        "incrementMiB": np.max(extra / _MIB, axis=1),
        "peakMiB": np.max(peak / _MIB, axis=1),
        "interval": np.percentile(totals[0] / totals[1:], [2.5, 97.5], axis=1).T,
    }
