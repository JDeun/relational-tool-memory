"""Stream-balanced accuracy before, during and after a temporary risk reversal."""

import numpy as np

PERIODS = (
    "all",
    "before",
    "reversed",
    "onset",
    "late",
    "returned",
    "recovery",
    "settled",
)
SEED = 867703


def _inputs(hits, start, end):
    x, a, b = map(np.asarray, (hits, start, end))
    if (
        x.ndim != 7
        or x.shape[:2] != (2, 3)
        or x.shape[2] < 2
        or x.shape[3:] != (2, 128, 64, 8)
        or x.dtype != np.bool_
    ):
        raise ValueError("Expected paired Boolean hit panels with at least two arms")
    for index, low in ((a, 8), (b, 40)):
        if (
            index.shape != (128,)
            or index.dtype != np.int64
            or np.any((index < low) | (index > low + 7))
        ):
            raise ValueError("Unexpected reversal boundary")
    return x, a, b


def grade(hits, start, end):
    """Difference cumulative counts at each stream's period boundaries."""
    x, a, b = _inputs(hits, start, end)
    left = np.stack((a * 0, a * 0, a, a, a + 4, b, b, b + 4))
    stop = np.full_like(b, 64)
    right = np.stack((stop, a, b, a + 4, b, stop, b + 4, stop))
    # At most 3 * 8 * 64 hits per stream. Reduce seeds and arrivals first.
    counts = x.sum(axis=(1, 6), dtype=np.int16)
    total = np.empty((*counts.shape[:-1], 65), dtype=np.int16)
    total[..., 0] = 0
    np.cumsum(counts, axis=-1, dtype=np.int16, out=total[..., 1:])
    streams = np.arange(128)
    successes = total[..., streams, right] - total[..., streams, left]
    rates = (successes / (24 * (right - left))).transpose(0, 2, 3, 1, 4)
    rate = rates.mean(axis=-1)

    draws = np.random.default_rng(SEED).integers(128, size=(4096, 128))
    freq = np.zeros((4096, 128))
    np.add.at(freq, (np.arange(4096)[:, None], draws), 1)
    gaps = rates[..., :1, :] - rates[..., 1:, :]
    sampled = (gaps.reshape(-1, 128) @ freq.T) / 128
    ci = np.quantile(sampled, (0.025, 0.975), axis=-1)
    return {
        "rate": rate,
        "delta": rate[..., :1] - rate[..., 1:],
        "interval": ci.T.reshape(*gaps.shape[:-1], 2),
    }


def recount(hits, start, end):
    """Slice each stream independently and resample explicit paired stream IDs."""
    x, start, end = _inputs(hits, start, end)
    rates = np.empty((128, 2, 2, len(PERIODS), x.shape[2]))
    for stream, (a, b) in enumerate(zip(start, end, strict=True)):
        spans = (
            slice(None),
            slice(a),
            slice(a, b),
            slice(a, a + 4),
            slice(a + 4, b),
            slice(b, None),
            slice(b, b + 4),
            slice(b + 4, None),
        )
        for period, span in enumerate(spans):
            block = x[:, :, :, :, stream, span, :]
            rates[stream, :, :, period] = block.mean(axis=(1, 4, 5)).swapaxes(1, 2)

    gaps = rates[..., :1] - rates[..., 1:]
    rng = np.random.default_rng(SEED)
    samples = np.empty((4096, *gaps.shape[1:]))
    # Keep each temporary gather small even for many arms.
    for batch in np.split(samples, 256):
        ids = rng.integers(128, size=(len(batch), 128))
        batch[:] = gaps[ids].mean(axis=1)
    return {
        "rate": rates.mean(axis=0),
        "delta": gaps.mean(axis=0),
        "interval": np.moveaxis(np.percentile(samples, (2.5, 97.5), axis=0), 0, -1),
    }
