"""Matched post-encoding reader benchmarks for single requests and batches."""

import numpy as np
from rtm_repair_memodayprofile_clock import measure
from rtm_repair_memodayprofile_data import schedule

_BATCHES = ((1, 128), (8, 32))


def design():
    """Fix the request samples and the balanced rotations before timing."""
    rng = np.random.default_rng(856504)
    rows = {}
    for batch, n in _BATCHES:
        length = n * batch
        rows[f"p{batch}"] = rng.permutation(256)[:length].reshape(n, batch)
        orders = np.tile(np.arange(32), length // 32)
        rows[f"o{batch}"] = rng.permutation(orders).reshape(n, batch)
        rows[f"plan{batch}"] = schedule(rng, n)
    return rows


def benchmark(fns, device="cuda"):
    """Time all four readers on identical request indices, including CPU return."""
    if len(fns) != 4 or not all(callable(f) for f in fns):
        raise ValueError("Expected four encoded-input readers")
    raw = design()
    for batch, n in _BATCHES:
        pairs = list(zip(raw[f"p{batch}"], raw[f"o{batch}"], strict=True))
        readers = [lambda i, fn=fn, pairs=pairs: fn(*pairs[i]) for fn in fns]
        times, pred = measure(readers, raw[f"plan{batch}"], device=device, warmups=4)
        if pred.shape != (n, 4, batch):
            raise ValueError("Reader did not return one decision per requested order")
        raw[f"time{batch}"] = times
        raw[f"pred{batch}"] = pred
    return raw


def _change(total):
    """Percentage change in elapsed time for arm zero relative to arms 1 to 3."""
    return 100 * (total[..., :1] / total[..., 1:] - 1)


def summarize(raw):
    """Batch wall percentiles, request throughput and CPU ms, peak memory and CIs."""
    rng = np.random.default_rng(856805)
    stats = []
    for batch, n in _BATCHES:
        values = np.asarray(raw.get(f"time{batch}"))
        if (
            values.shape != (n, 4, 4)
            or values.dtype != np.float64
            or not np.isfinite(values).all()
        ):
            raise ValueError("Incomplete timing or memory record")
        wall, cpu, increment, peak = np.moveaxis(values, -1, 0)
        if (wall <= 0).any() or (values < 0).any() or (increment > peak).any():
            raise ValueError("Invalid time or memory allocation")
        total = wall.sum(axis=0)
        p50, p95 = np.quantile(wall, (0.5, 0.95), axis=0)
        # Keep each batch intact, applying the same draw to all four readers.
        index = rng.integers(n, size=(4096, n))
        sampled = _change(wall[index].sum(axis=1))
        stats.append(
            {
                "p50": p50,
                "p95": p95,
                "rps": 1000 * n * batch / total,
                "cpuMs": cpu.mean(axis=0) / batch,
                "peakMiB": peak.max(axis=0) / 2**20,
                "incrementMiB": increment.max(axis=0) / 2**20,
                "change": _change(total),
                "interval": np.quantile(sampled, (0.025, 0.975), axis=0).T,
            }
        )
    result = {key: np.stack([s[key] for s in stats]) for key in stats[0]}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite resource summary")
    return result
