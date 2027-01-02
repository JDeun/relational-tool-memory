"""Accuracy and measured resources across eight passes of the cache experiment."""

from math import fsum

import numpy as np

SEED = 869502
GROUPS = ("all", "cold", "reuse", "wrong", "restored", "textReplaced", "allHits")
_PASSES = (
    tuple(range(8)),
    (0,),
    (1, 5),
    (2, 6),
    (3, 7),
    (4,),
    (1, 2, 3, 5, 6, 7),
)


def _inputs(raw, expected, target):
    time = np.asarray(raw["time"])
    if (
        time.shape != (128, 4, 4)
        or time.dtype != np.float64
        or not np.isfinite(time).all()
        or (time < 0).any()
        or (time[..., 0] == 0).any()
        or (time[..., 2] > time[..., 3]).any()
    ):
        raise ValueError("Invalid wall, CPU or CUDA measurements")
    pred, expected, target = map(np.asarray, (raw["timedPred"], expected, target))
    for days, shape in (
        (pred, (128, 4, 8)),
        (expected, (4, 8, 128)),
        (target, (8, 128)),
    ):
        if (
            days.shape != shape
            or days.dtype != np.int64
            or ((days < 0) | (days > 7)).any()
        ):
            raise ValueError("Expected int64 delivery day codes in [0, 7]")
    return time, pred, expected, target


def summarize(raw, expected, target):
    """Pool batches per group and resample within passes, paired across arms."""
    time, pred, expected, target = _inputs(raw, expected, target)
    answers = pred.swapaxes(0, 1).reshape(4, 8, 128)
    correct = (answers == target).sum(axis=2)
    mismatch = (answers != expected).sum(axis=2)
    time = time.reshape(8, 16, 4, 4)
    draws = np.random.default_rng(SEED).integers(16, size=(4096, 8, 16))
    samples = time[np.arange(8)[:, None], draws, :, 0].sum(axis=2)
    groups = []
    for passes in _PASSES:
        hits = correct[:, passes].sum(axis=1)
        measurements = time[list(passes)].reshape(-1, 4, 4)
        wall, cpu, extra, peak = np.moveaxis(measurements, -1, 0)
        elapsed = wall.sum(axis=0)
        totals = samples[:, passes].sum(axis=1)
        ratio = totals[:, :1] / totals[:, 1:]
        groups.append(
            {
                "hits": hits,
                "mismatch": mismatch[:, passes].sum(axis=1),
                "wallMs": elapsed,
                "cpuMs": cpu.sum(axis=0) / (128 * len(passes)),
                "batchMs": np.quantile(wall, [0.5, 0.95], axis=0).T,
                "correctPerSecond": 1000 * hits / elapsed,
                "incrementMiB": extra.max(axis=0) / 2**20,
                "peakMiB": peak.max(axis=0) / 2**20,
                "interval": np.quantile(ratio, [0.025, 0.975], axis=0).T,
            }
        )
    return {key: np.stack([g[key] for g in groups]) for key in groups[0]}


def _bounds(values, probabilities):
    """Linear interpolation between successive sorted observations."""
    ordered = np.sort(values)
    result = []
    for p in probabilities:
        pos = (len(ordered) - 1) * p
        low = int(pos)
        result.append(ordered[low] + (pos - low) * (ordered[low + 1] - ordered[low]))
    return result


def recount(raw, expected, target):
    """Replay request indices and independently count each bootstrap multiplicity."""
    time, pred, expected, target = _inputs(raw, expected, target)
    out = {
        "hits": np.zeros((7, 4), dtype=np.int64),
        "mismatch": np.zeros((7, 4), dtype=np.int64),
        "wallMs": np.empty((7, 4)),
        "cpuMs": np.empty((7, 4)),
        "batchMs": np.empty((7, 4, 2)),
        "correctPerSecond": np.empty((7, 4)),
        "incrementMiB": np.empty((7, 4)),
        "peakMiB": np.empty((7, 4)),
        "interval": np.empty((7, 3, 2)),
    }
    stages = (
        "cold",
        "reuse",
        "wrong",
        "restored",
        "textReplaced",
        "reuse",
        "wrong",
        "restored",
    )
    draws = np.random.default_rng(SEED).integers(16, size=(4096, 8, 16))
    # Flatten each draw and pass into a disjoint range of 16 batch IDs.
    draws += 16 * np.arange(4096 * 8).reshape(4096, 8, 1)
    counts = np.bincount(draws.ravel(), minlength=4096 * 128).reshape(4096, 128)
    for g, name in enumerate(GROUPS):
        batches = []
        for batch in range(128):
            step, block = divmod(batch, 16)
            hit = step % 4 != 0
            if name not in ("all", stages[step]) and not (name == "allHits" and hit):
                continue
            batches.append(batch)
            for offset in range(8):
                row = 8 * block + offset
                day = pred[batch, :, offset]
                out["hits"][g] += day == target[step, row]
                out["mismatch"][g] += day != expected[:, step, row]
        sampled = counts[:, batches] @ time[batches, :, 0]
        for arm in range(4):
            wall, cpu, extra, peak = time[batches, arm].T
            elapsed = fsum(wall)
            out["wallMs"][g, arm] = elapsed
            out["cpuMs"][g, arm] = fsum(cpu) / len(batches) / 8
            out["batchMs"][g, arm] = _bounds(wall, (0.5, 0.95))
            out["correctPerSecond"][g, arm] = out["hits"][g, arm] / (elapsed / 1000)
            out["incrementMiB"][g, arm] = max(extra) / 1048576
            out["peakMiB"][g, arm] = max(peak) / 1048576
            if arm:
                out["interval"][g, arm - 1] = _bounds(
                    sampled[:, 0] / sampled[:, arm], (0.025, 0.975)
                )
    return out
