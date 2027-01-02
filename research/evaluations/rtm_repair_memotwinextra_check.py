"""Independent replay of the R8344 budget of 32 additional confirmations."""

import numpy as np


def _validate(margin, one, two, group):
    if (
        margin.shape != (128, 4)
        or margin.dtype != np.float64
        or not np.isfinite(margin).all()
        or (margin < 0).any()
    ):
        raise ValueError("Expected four finite nonnegative score gaps per request")
    for data in (one, two):
        if data.shape != (128, 5) or data.dtype.kind != "b":
            raise ValueError("Expected binary successes for each reader")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight requests per language and expression group")


def _allocate(copies, gap, correction):
    # A stable sort keeps the original row index as the second key. Each
    # row's copies occupy one contiguous interval in the ordered multiset.
    order = np.argsort(gap, kind="stable")
    ends = np.cumsum(copies[:, order], axis=1, dtype=np.int16)
    # Intersect these intervals with the first 32 positions. If the last
    # selected row has more copies than remaining slots, use only that many.
    capped = np.minimum(ends, 32)
    allocation = np.diff(capped, axis=1, prepend=np.int16(0))
    return allocation @ correction[order]


def check(margin, one, two, group, z):
    """Verify allocation, paired bootstrap contrasts and both decision gates."""
    margin, one, two, group = map(np.asarray, (margin, one, two, group))
    _validate(margin, one, two, group)
    draws = np.random.default_rng(834404).integers(8, size=(4096, 8))
    # Row zero is the original sample. Subsequent rows are resampled families.
    multiplicity = np.ones((4097, 8), np.int16)
    multiplicity[1:] = (draws[..., None] == np.arange(8)).sum(axis=1)
    copies = multiplicity[:, group % 8]
    base = copies @ one.astype(np.int16)
    change = two.astype(np.int16) - one.astype(np.int16)

    totals = np.empty((len(copies), 7), np.float64)
    totals[:, 0] = base[:, 0] + _allocate(copies, margin[:, 0], change[:, 0])
    totals[:, 1] = base[:, 0] + (copies @ change[:, 0]) / 4
    totals[:, 2] = base[:, 0] + _allocate(copies, -margin[:, 0], change[:, 0])
    for j in range(4):
        totals[:, 3 + j] = base[:, 1 + j] + _allocate(
            copies, margin[:, j], change[:, 1 + j]
        )
    leads = (totals[:, :1] - totals[:, 1:]) / 128
    gaps = np.column_stack((leads[:, :2], leads[:, 2:].min(axis=1)))
    interval = np.percentile(gaps[1:], (2.5, 97.5), axis=0).T
    passed = (gaps[0] >= 0.02) & (interval[:, 0] > 0)
    result = {
        "counts": totals[0].copy(),
        "delta": gaps[0].copy(),
        "interval": interval,
        "improved": np.asarray(passed[:2].all()),
        "internal": np.asarray(passed.all()),
    }
    for name, expected in result.items():
        actual = np.asarray(z[name])
        if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
            raise AssertionError(f"Unexpected shape or type for {name}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, expected, atol=1e-12, rtol=0, err_msg=name
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=name)
    return result
