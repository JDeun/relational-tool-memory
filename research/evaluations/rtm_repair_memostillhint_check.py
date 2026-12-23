"""R8376. Independent budget replay using explicit paired request copies."""

import numpy as np


def _batches(group):
    if (
        group.shape != (256,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(32), 8))
    ):
        raise ValueError("Expected eight requests per language and wording family")
    families = np.stack([np.flatnonzero(group % 16 == f) for f in range(16)])
    draws = np.random.default_rng(837404).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    return np.vstack((np.arange(256), families[draws].reshape(4096, 256)))


def _choose(rows, gap):
    # Compute a unique priority for each original request. Equal priorities
    # in a resample are copies of the same request with identical outcomes.
    earlier = np.arange(256)[:, None] < np.arange(256)
    smaller = gap[:, None] < gap
    tied = gap[:, None] == gap
    priority = (smaller | (tied & earlier)).sum(axis=0)
    places = np.argpartition(priority[rows], 63, axis=1)[:, :64]
    return np.take_along_axis(rows, places, axis=1)


def check(gap, one, two, group, z):
    """Compare the weighted-write priority with both allocation and action controls."""
    gap, one, two, group = map(np.asarray, (gap, one, two, group))
    if (
        gap.shape != (256, 6)
        or gap.dtype != np.float64
        or not np.isfinite(gap).all()
        or (gap < 0).any()
    ):
        raise ValueError("Expected six finite nonnegative gaps for each request")
    for wins in (one, two):
        if wins.shape != (256, 4) or wins.dtype.kind != "b":
            raise ValueError("Expected four binary seven-row results per request")
    rows = _batches(group)
    initial = one[rows].sum(axis=1)
    change = two.astype(np.int64) - one
    totals = np.empty((len(rows), 11), dtype=np.float64)
    totals[:, 1] = (3 * initial[:, 0] + two[rows, 0].sum(axis=1)) / 4
    for col, arm in enumerate((0, 2, 3, 4, 5, 6)):
        chosen = _choose(rows, gap[:, col])
        totals[:, arm] = initial[:, 0] + change[chosen, 0].sum(axis=1)
        if col == 0:
            # Apply the same internal priority, but execute the direct hybrid rule.
            totals[:, 10] = initial[:, 1] + change[chosen, 1].sum(axis=1)
        elif col >= 3:
            reader = col - 2
            totals[:, col + 4] = initial[:, reader] + change[chosen, reader].sum(axis=1)

    leads = (totals[:, :1] - totals[:, 1:]) / 256
    gaps = np.column_stack(
        (leads[:, :6].min(axis=1), leads[:, 6:9].min(axis=1), leads[:, 9])
    )
    interval = np.percentile(gaps[1:], (2.5, 97.5), axis=0).T
    passed = (gaps[0] >= 0.02) & (interval[:, 0] > 0)
    result = {
        "counts": totals[0].copy(),
        "delta": gaps[0].copy(),
        "interval": interval,
        "improved": passed[:2].all(),
        "internal": passed.all(),
    }
    for key, expected in result.items():
        actual = np.asarray(z[key])
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise AssertionError(f"Invalid layout for {key}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, expected, rtol=0, atol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=key)
    return result
