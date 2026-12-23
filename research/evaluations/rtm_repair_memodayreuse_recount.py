"""R8559. Independently replay repeated-request timings and paired intervals."""

from math import fsum

import numpy as np


def _at(sorted_rows, probability):
    """Linearly interpolate the two neighboring order statistics."""
    index, weight = divmod((len(sorted_rows) - 1) * probability, 1)
    i = int(index)
    return sorted_rows[i] * (1 - weight) + sorted_rows[i + 1] * weight


def _ratios(elapsed):
    live, choice, internal, table = np.moveaxis(elapsed, -1, 0)
    return 100 * np.stack(
        (
            (choice - live) / live,
            (table - internal) / internal,
            (table - choice) / choice,
            (internal - live) / live,
        ),
        axis=-1,
    )


def _measurements(raw, key, shape):
    x = np.asarray(raw.get(key))
    if (
        x.dtype != np.float64
        or x.shape != shape
        or not np.isfinite(x).all()
        or x.min() < 0
    ):
        raise ValueError(f"Invalid {key} measurements")
    return x


def recount(raw, family):
    """Sum each time window separately and gather sampled families by index."""
    times = _measurements(raw, "cost", (256, 4, 17, 2))
    peak = _measurements(raw, "peaks", (256, 4, 2))
    if not times[:, :, 2:, 0].all() or (peak[..., 1] < peak[..., 0]).any():
        raise ValueError("Nonpositive request latency or inverted allocator peaks")
    labels = np.asarray(family)
    if (
        labels.shape != (256,)
        or labels.dtype != np.int64
        or labels.min() != 0
        or labels.max() != 31
        or not (np.bincount(labels) == 8).all()
    ):
        raise ValueError("Expected 32 families, each with eight notices")
    members = labels.argsort(kind="stable").reshape(32, 8)
    draws = np.random.default_rng(855803).integers(0, 32, (4096, 32))
    result = {
        key: np.empty((2, 4, 4))
        for key in ("mean", "p50", "p95", "rps", "cpuMs", "change")
    }
    result["interval"] = np.empty((2, 4, 4, 2))
    # With offset zero we charge encoding. Offset one starts at preparation.
    for offset in (0, 1):
        for j, requests in enumerate((1, 5, 10, 15)):
            index = (offset, j)
            window = times[:, :, offset : requests + 2]
            wall, cpu = window.sum(axis=2).transpose(2, 0, 1)
            elapsed = np.array([fsum(arm) for arm in wall.T])
            result["mean"][index] = elapsed / 256
            ordered = np.sort(wall, axis=0)
            result["p50"][index] = _at(ordered, 0.5)
            result["p95"][index] = _at(ordered, 0.95)
            result["rps"][index] = 256 * requests / (elapsed / 1000)
            result["cpuMs"][index] = [fsum(arm) / (256 * requests) for arm in cpu.T]
            result["change"][index] = _ratios(elapsed)
            grouped = wall[members].sum(axis=1)
            sampled = grouped[draws].sum(axis=1)
            ordered = np.sort(_ratios(sampled), axis=0)
            result["interval"][index] = np.column_stack(
                (_at(ordered, 0.025), _at(ordered, 0.975))
            )
    result["stageMean"] = np.array(
        [fsum(stage) / 256 for stage in times.reshape(256, -1).T]
    ).reshape(4, 17, 2)
    result["incrementMiB"], result["peakMiB"] = peak.max(axis=0).T / 1048576
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite timing summary")
    return result
