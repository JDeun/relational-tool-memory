"""Paired bilingual all-seven performance for one R8332 backbone."""

import numpy as np


def metrics(success, group, near):
    """Compare the soft reader to six individual and six direct controls."""
    success, group, near = map(np.asarray, (success, group, near))
    if success.shape != (128, 13) or success.dtype.kind != "b":
        raise ValueError("Expected 128 sets of thirteen boolean outcomes")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight requests in each language and wording family")
    if (
        near.shape != (128,)
        or near.dtype.kind != "b"
        or not np.array_equal(np.sort(group[near]), np.repeat(np.arange(16), 2))
    ):
        raise ValueError("Expected two near requests per group")

    counts = success.sum(axis=0, dtype=np.int64)
    near_counts = np.stack((success[near].sum(0), success[~near].sum(0)))
    # Each family includes both languages and the same eight conditions.
    families = np.zeros((8, 13), dtype=np.int64)
    np.add.at(families, group % 8, success)
    draws = np.random.default_rng(833204).integers(8, size=(4096, 8))
    totals = np.vstack((counts, families[draws].sum(axis=1)))
    controls = np.column_stack((totals[:, 1:7], totals[:, 7:].max(axis=1)))
    gaps = (totals[:, :1] - controls) / 128
    delta = gaps[0]
    interval = np.quantile(gaps[1:], (0.025, 0.975), axis=0).T

    # The hard reader is a descriptive contrast outside both decisions.
    passed = (delta >= 0.02) & (interval[:, 0] > 0)
    return {
        "counts": counts,
        "nearCounts": near_counts,
        "delta": delta,
        "interval": interval,
        "improved": passed[1:5].all(),
        "internal": passed[1:].all(),
    }
