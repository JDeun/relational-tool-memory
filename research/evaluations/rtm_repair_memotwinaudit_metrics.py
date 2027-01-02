"""R8347. Evaluate repeat-versus-new checks under a noisy first response."""

import numpy as np


def metrics(success, group):
    """Score a single model, weighting clean and reversed reports three to one."""
    success, group = map(np.asarray, (success, group))
    if success.shape != (128, 2, 10) or success.dtype.kind != "b":
        raise ValueError(
            "Expected two report conditions and ten binary wins per request"
        )
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight requests per language and expression family")

    counts = success.sum(axis=0, dtype=np.int64)
    expected = (3 * counts[0] + counts[1]) / 512
    # Keep the two responses and paired translations in the same draw.
    units = 3 * success[:, 0] + success[:, 1]
    families = np.zeros((8, 10), dtype=np.int64)
    np.add.at(families, group % 8, units)
    draws = np.random.default_rng(834704).integers(8, size=(4096, 8))
    rates = np.vstack((expected, families[draws].sum(axis=1) / 512))
    # Reselect both strongest competitors in every sample. Ties share a rate.
    best = np.column_stack((rates[:, 1:4].max(axis=1), rates[:, 4:].max(axis=1)))
    gaps = rates[:, :1] - best
    interval = np.quantile(gaps[1:], (0.025, 0.975), axis=0).T
    passed = (gaps[0] >= 0.02) & (interval[:, 0] > 0)
    return {
        "counts": counts,
        "expected": expected,
        "delta": gaps[0],
        "interval": interval,
        "improved": passed[0],
        "internal": passed.all(),
    }
