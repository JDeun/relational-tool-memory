"""Brute-force strict resource comparisons under optimistic batch edits."""

import numpy as np


def _metrics(times, peaks, baselines, mask=0):
    # Inputs are Python integers. A total may exceed the signed int64 range.
    elapsed = peak = extra = 0
    for batch, (t, p, b) in enumerate(zip(times, peaks, baselines, strict=True)):
        if mask & (1 << batch):
            t, p = 1, b
        elapsed += t
        peak = max(peak, p)
        extra = max(extra, p - b)
    return elapsed, peak, extra


def enumerate_plans(ns, peak, baseline):
    """Return strict wins [mask, repeat, metric] for candidate path 2.

    A set bit permits reducing that batch to 1 ns and its own measured
    baseline in all three repeats. Each metric must beat every unchanged
    direct path in its repeat. Columns are total time, peak and peak increase.
    """
    for values in (ns, peak, baseline):
        if (
            not isinstance(values, np.ndarray)
            or np.ma.isMaskedArray(values)
            or values.dtype != np.int64
            or values.shape != (3, 10, 8)
        ):
            raise ValueError("Expected int64 arrays of shape (3, 10, 8)")
    if (ns <= 0).any() or (baseline < 0).any() or (peak < baseline).any():
        raise ValueError("Expected positive times and 0 <= baseline <= peak")

    wins = np.empty((256, 3, 3), dtype=np.bool_)
    for repeat, (times, peaks, bases) in enumerate(
        zip(ns.tolist(), peak.tolist(), baseline.tolist(), strict=True)
    ):
        direct = [_metrics(times[i], peaks[i], bases[i]) for i in (0, 3, 4, 7, 8)]
        for mask in range(256):
            candidate = _metrics(times[2], peaks[2], bases[2], mask)
            for metric, score in enumerate(candidate):
                wins[mask, repeat, metric] = all(score < d[metric] for d in direct)
    return wins
