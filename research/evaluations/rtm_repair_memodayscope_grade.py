"""R8568. Score both policies for one destination on matched delivery orders."""

import numpy as np

SEED = 856803
METRICS = ("overall", "paired")
_DENOM = np.array([8192, 4096], dtype=np.int64)[:, None]


def _gaps(counts):
    """Choose the best of the eight direct readers from pooled hit totals."""
    best = counts[..., 3:11].max(axis=-1)
    rivals = np.stack(
        (
            counts[..., 1],
            counts[..., 2],
            best,
            counts[..., 11],
            counts[..., 12],
            counts[..., 13],
        ),
        axis=-1,
    )
    return (counts[..., :1] - rivals) / (3 * _DENOM)


def _intervals(cells):
    """Pair both language versions, destinations, policies, models and seeds."""
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 2, 32))
    flat = cells.reshape(-1, 1024).astype(np.float64)
    gaps = np.empty((len(draws), 2, 2, 6))
    for start in range(0, len(draws), 256):
        subset = slice(start, start + 256)
        block = draws[subset]
        weights = np.zeros((len(block), 2, 32))
        np.add.at(
            weights,
            (np.arange(len(block))[:, None, None], np.arange(2)[:, None], block),
            1,
        )
        # Only this block's family-by-order multiplicities are materialized.
        cross = weights[:, 0, :, None] * weights[:, 1, None, :]
        totals = cross.reshape(len(block), 1024) @ flat.T
        gaps[subset] = _gaps(totals.reshape(len(block), 2, 2, 18))
    return np.moveaxis(np.quantile(gaps, (0.025, 0.975), axis=0), 0, -1)


def grade(pred, pairs, permutation):
    """Return rates in overall/paired order and matched differences from arm zero."""
    pred, pairs, permutation = map(np.asarray, (pred, pairs, permutation))
    if (
        pred.shape != (2, 3, 18, 256, 32)
        or pairs.shape != (32, 2)
        or any(x.dtype != np.int64 or x.min() < 0 or x.max() > 7 for x in (pred, pairs))
        or (pairs[:, 0] == pairs[:, 1]).any()
    ):
        raise ValueError(
            "Expected 18 predictions and distinct zero-based candidate days"
        )
    if (
        permutation.shape != (256,)
        or permutation.dtype != np.int64
        or not np.array_equal(np.sort(permutation), np.arange(256))
    ):
        raise ValueError("Expected a mapping from displayed to canonical notice IDs")
    source = (permutation // 2 % 2) ^ (permutation % 2)
    language = permutation // 4 % 2
    target = pairs.T[source]
    hit = pred == target

    def subgroup(labels):
        return np.stack(
            [hit[..., labels == k, :].mean(axis=(1, 3, 4)) for k in (0, 1)], axis=1
        )

    # Restore family, language, policy, destination and order. Requiring both
    # hits reduces only the policy axis, holding the requested destination fixed.
    canonical = hit.take(permutation.argsort(), axis=3).reshape(
        2, 3, 18, 32, 2, 2, 2, 32
    )
    overall = canonical.sum(axis=(4, 5, 6), dtype=np.int16)
    paired = canonical.all(axis=5).sum(axis=(4, 5), dtype=np.int16)
    cells = np.stack((overall, paired), axis=2)
    by_seed = cells.sum(axis=(-2, -1), dtype=np.int64) / _DENOM
    pooled = cells.sum(axis=1, dtype=np.int64)
    totals = pooled.sum(axis=(-2, -1))
    delta = _gaps(totals)
    interval = _intervals(pooled)
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    return {
        "target": target,
        "rate": totals / (3 * _DENOM),
        "byPolicy": subgroup(source),
        "byLanguage": subgroup(language),
        "bySeed": by_seed,
        "delta": delta,
        "interval": interval,
        "passed": passed,
        "eligible": passed.all(axis=(1, 2)),
    }
