"""Independently verify paired layout intervals and the three adoption criteria."""

import numpy as np


def _totals(values, arms, limit):
    values = np.asarray(values)
    if (
        values.shape != (16, 4, 64, arms)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values > limit)
        or not np.array_equal(values, values.astype(np.int64))
    ):
        raise ValueError(f"Expected counts in [0, {limit}] for {arms} paths")
    # A layout carries all 64 maps together. Use signed sums before subtraction.
    return values.sum(axis=2, dtype=np.int64)


def _intervals(difference, weights):
    """Sort integer bootstrap totals and interpolate at 1/40 and 39/40."""
    draws = weights @ difference.reshape(16, -1)
    draws.sort(axis=0)
    endpoints = []
    for numerator in (1, 39):
        i, r = divmod((len(draws) - 1) * numerator, 40)
        endpoints.append(((40 - r) * draws[i] + r * draws[i + 1]) / (40 * 16 * 64))
    return np.stack(endpoints, axis=-1).reshape(*difference.shape[1:], 2)


def check(hits, errors, results):
    """Check soft minus comparator hits and comparator minus hard site errors."""
    correct = _totals(hits, 7, 512)
    wrong = _totals(errors, 4, 32)
    rng = np.random.default_rng(913205)
    samples = rng.integers(16, size=(4096, 16))
    weights = np.stack([np.bincount(row, minlength=16) for row in samples])
    hit_ci = _intervals(correct[:, :, :1] - correct, weights)
    err_ci = _intervals(wrong - wrong[:, :, :1], weights)
    hit_mean = correct.sum(axis=0) / (16 * 64)
    err_mean = wrong.sum(axis=0) / (16 * 64)
    for key, expected in (
        ("hitMean", hit_mean),
        ("errMean", err_mean),
        ("hitCI", hit_ci),
        ("errCI", err_ci),
    ):
        recorded = np.asarray(results[key])
        if recorded.shape != expected.shape or recorded.dtype.kind not in "fiu":
            raise ValueError(f"Invalid {key} table")
        np.testing.assert_allclose(
            recorded, expected, atol=1e-10, rtol=0, equal_nan=False, err_msg=key
        )

    # Condition zero preserves the order. Condition two permutes every site.
    gain = hit_mean[2, 0] - hit_mean[2]
    robust = (
        err_mean[0, 0] <= 0.25
        and err_mean[2, 1] - err_mean[2, 0] >= 0.5
        and err_ci[2, 1, 0] > 0
    )
    useful = (
        gain[1] >= 4 and hit_ci[2, 1, 0] > 0 and hit_mean[0, 1] - hit_mean[0, 0] <= 4
    )
    unique = all(gain[j] >= 8 and hit_ci[2, j, 0] > 0 for j in (5, 6))
    for key, expected in (("robust", robust), ("useful", useful), ("unique", unique)):
        flag = np.asarray(results[key])
        if flag.shape != () or flag.dtype.kind != "b":
            raise ValueError(f"Expected one boolean for {key}")
        np.testing.assert_equal(flag.item(), bool(expected), err_msg=key)
