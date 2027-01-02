"""Cumulative cost of preparing one notice and answering up to 15 requests."""

import numpy as np

HORIZONS = (1, 5, 10, 15)
COMPARISONS = ((1, 0), (3, 2), (3, 1), (2, 0))
SEED = 855803


def _change(totals):
    """Percent change in total wall time, negative for a faster method."""
    method, reference = zip(*COMPARISONS, strict=True)
    return 100 * (totals[..., method] / totals[..., reference] - 1)


def _intervals(wall, family):
    # Preserve all eight notices of a sampled family across all methods,
    # horizons and both definitions of cumulative time.
    grouped = np.zeros((32, 2, 4, 4))
    np.add.at(grouped, family, wall)
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    weights = np.zeros((4096, 32))
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    totals = (weights @ grouped.reshape(32, -1)).reshape(-1, 2, 4, 4)
    bounds = np.quantile(_change(totals), (0.025, 0.975), axis=0)
    return np.moveaxis(bounds, 0, -1)


def cost(raw, family):
    """Report per-notice wall ms, requests/s and process CPU ms per request.

    The leading axes are encoding included/excluded, horizon, then method
    or comparison. Both views charge preparation exactly once. Stage means
    use method, stage and wall/CPU axes. Peaks are maxima across notices.
    """
    times, peaks, family = map(np.asarray, (raw.get("cost"), raw.get("peaks"), family))
    if (
        family.shape != (256,)
        or family.dtype != np.int64
        or not np.array_equal(np.sort(family), np.repeat(np.arange(32), 8))
    ):
        raise ValueError("Expected eight notices for each of 32 families")
    if (
        times.shape != (256, 4, 17, 2)
        or times.dtype != np.float64
        or not np.isfinite(times).all()
        or (times < 0).any()
        or (times[:, :, 2:, 0] == 0).any()
    ):
        raise ValueError(
            "Expected finite nonnegative times with positive request latency"
        )
    if (
        peaks.shape != (256, 4, 2)
        or peaks.dtype != np.float64
        or not np.isfinite(peaks).all()
        or (peaks < 0).any()
        or (peaks[..., 0] > peaks[..., 1]).any()
    ):
        raise ValueError("Expected nonnegative incremental and total CUDA peaks")

    # Index zero of this prefix is preparation alone. Each following index
    # adds a real request. Avoid subtracting a large encoding time afterward.
    requests = np.asarray(HORIZONS)
    prefix = times[:, :, 1:].cumsum(axis=2)[:, :, requests]
    both = np.stack((prefix + times[:, :, :1], prefix), axis=1).swapaxes(2, 3)
    wall, cpu = both[..., 0], both[..., 1]
    total = wall.sum(axis=0)
    p50, p95 = np.quantile(wall, (0.5, 0.95), axis=0)
    result = {
        "mean": total / len(family),
        "p50": p50,
        "p95": p95,
        "rps": 1000 * len(family) * requests[:, None] / total,
        "cpuMs": cpu.mean(axis=0) / requests[:, None],
        "stageMean": times.mean(axis=0),
        "incrementMiB": peaks[:, :, 0].max(axis=0) / 2**20,
        "peakMiB": peaks[:, :, 1].max(axis=0) / 2**20,
        "change": _change(total),
        "interval": _intervals(wall, family),
    }
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError("Nonfinite cumulative cost statistic")
    return result
