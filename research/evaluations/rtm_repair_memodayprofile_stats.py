"""Batch latency and paired wall-time comparisons for one frozen backbone."""

import numpy as np

SETTINGS = ("full1", "full8", "cached1", "cached8")
COMPARISONS = ((1, 0), (2, 0), (3, 0), (2, 3))
SEED = 855104


def _change(totals):
    """Percent change from the reference arm, with negative meaning faster."""
    arm, reference = zip(*COMPARISONS, strict=True)
    return 100 * (totals[..., arm] / totals[..., reference] - 1)


def summarize(raw, *, seed=SEED):
    """Rows are settings. Change and interval columns follow COMPARISONS.

    Other columns follow the measured arm order. p50 and p95 are milliseconds
    per batch, cpuMs is per request, and rps uses total elapsed wall time.
    """
    rng = np.random.default_rng(seed)
    result = {
        key: np.empty((4, 4), dtype=np.float64)
        for key in ("p50", "p95", "rps", "cpuMs", "peakMiB", "incrementMiB", "change")
    }
    result["interval"] = np.empty((4, 4, 2), dtype=np.float64)
    for k, key in enumerate(SETTINGS):
        batch = int(key[-1])
        n = 128 if batch == 1 else 32
        x = np.asarray(raw.get(key))
        if x.shape != (n, 4, 4) or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key} capture")
        wall, cpu, increment, peak = np.moveaxis(x, -1, 0)
        if (
            (wall <= 0).any()
            or (cpu < 0).any()
            or (increment < 0).any()
            or (increment > peak).any()
        ):
            raise ValueError(f"Invalid {key} time or allocation")
        result["p50"][k], result["p95"][k] = np.percentile(wall, (50, 95), axis=0)
        elapsed = wall.sum(axis=0)
        result["rps"][k] = 1000 * batch * n / elapsed
        result["cpuMs"][k] = cpu.mean(axis=0) / batch
        result["peakMiB"][k] = peak.max(axis=0) / 2**20
        result["incrementMiB"][k] = increment.max(axis=0) / 2**20
        result["change"][k] = _change(elapsed)
        # One index vector per draw preserves common requests across all arms.
        draw = rng.integers(n, size=(4096, n))
        sampled = _change(wall[draw].sum(axis=1))
        result["interval"][k] = np.quantile(sampled, (0.025, 0.975), axis=0).T
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError("Nonfinite resource statistic")
    return result
