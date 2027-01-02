"""Paired accuracy by model and environment with independent language samples."""

import numpy as np

SEED = 870903


def _inputs(pred, target):
    pred, target = np.asarray(pred), np.asarray(target)
    if (
        pred.shape != (2, 3, 11, 2, 256, 32, 4)
        or target.shape != (256, 32, 4)
        or any(
            x.dtype != np.int64 or x.min() < 0 or x.max() > 7 for x in (pred, target)
        )
    ):
        raise ValueError("Expected complete int64 day panels with codes in [0, 7]")
    return pred, target


def grade(pred, target):
    """Keep all rules, accounts, current states and seeds in each family draw."""
    pred, target = _inputs(pred, target)
    hits = (pred == target).reshape(2, 3, 11, 2, 32, 2, 4, 32, 4)
    # model, environment, language, arm, family
    cells = hits.sum(axis=(1, 6, 7, 8)).transpose(0, 2, 4, 1, 3)
    totals = cells.sum(axis=(2, 4))
    size = 3 * target.size
    difference = cells[:, :, :, :1] - cells[:, :, :, 1:]
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 2, 32))
    # One weight vector per draw and language, shared across every comparison.
    slots = draws + 32 * np.arange(4096 * 2).reshape(4096, 2, 1)
    counts = np.bincount(slots.ravel(), minlength=4096 * 64).reshape(4096, 64)
    rows = difference.transpose(2, 4, 0, 1, 3).reshape(64, -1)
    samples = (counts @ rows).reshape(4096, 2, 2, 10) / size
    return {
        "rate": totals / size,
        "byLanguage": cells.sum(axis=-1) / (size // 2),
        "delta": (totals[..., :1] - totals[..., 1:]) / size,
        "interval": np.moveaxis(np.quantile(samples, [0.025, 0.975], axis=0), 0, -1),
    }


def recount(pred, target):
    """Decode canonical notice IDs explicitly and gather sampled families directly."""
    pred, target = _inputs(pred, target)
    cells = np.zeros((2, 32, 2, 2, 11), dtype=np.int64)
    for notice, truth in enumerate(target):
        family, language = divmod(notice // 4, 2)
        good = pred[:, :, :, :, notice] == truth
        cells[language, family] += good.sum(axis=(1, 4, 5)).swapaxes(1, 2)
    by_language = cells.sum(axis=1).transpose(1, 2, 0, 3) / (128 * 3 * 32 * 4)
    totals = cells.sum(axis=(0, 1))
    size = 256 * 3 * 32 * 4
    rng = np.random.default_rng(SEED)
    intervals = np.empty((4096, 2, 2, 10))
    for sample in np.split(intervals, 16):
        ids = rng.integers(32, size=(len(sample), 2, 32))
        a = cells[0, ids[:, 0]].sum(axis=1)
        b = cells[1, ids[:, 1]].sum(axis=1)
        pooled = a + b
        sample[:] = (pooled[..., :1] - pooled[..., 1:]) / size
    return {
        "rate": totals / size,
        "byLanguage": by_language,
        "delta": (totals[..., :1] - totals[..., 1:]) / size,
        "interval": np.percentile(intervals, [2.5, 97.5], axis=0).transpose(1, 2, 3, 0),
    }
