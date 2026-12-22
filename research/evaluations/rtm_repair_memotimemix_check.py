"""Independent crossed-language robustness check for R8329."""

from math import comb

import numpy as np


def check(success, group, z):
    """Rebuild the candidate and strongest competing performance in each draw."""
    success, group = np.asarray(success), np.asarray(group)
    if (
        success.shape != (256, 128, 7)
        or success.dtype != np.float64
        or not ((0 <= success) & (success <= 1)).all()
    ):
        raise ValueError("Expected seven finite probabilities per mask and request")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight requests in each of sixteen language groups")

    # Each of eight families contains sixteen requests across the two languages.
    order = np.argsort(group % 8)
    cells = np.zeros((8, 9, 7), dtype=np.float64)
    for mask, decisions in enumerate(success):
        cells[:, mask.bit_count()] += decisions[order].reshape(8, 16, 7).sum(axis=1)
    totals = np.array([128 * comb(8, k) for k in range(9)], dtype=np.int64)
    counts = cells.sum(axis=0)

    draws = np.random.default_rng(832904).integers(8, size=(4096, 8))
    freq = np.stack([(draws == k).sum(axis=1) for k in range(8)], axis=1)
    # Row zero is the original population. Re-select the limiting degree
    # per method and the best competing method per metric in every row.
    weights = np.vstack((np.ones(8, dtype=np.int64), freq))
    rates = np.einsum("bf,fkm->bkm", weights, cells[:, :5]) / totals[None, :5, None]
    metrics = np.stack((rates.min(axis=1), rates.mean(axis=1), rates[:, 0]), axis=1)
    gaps = metrics[:, :, 0] - metrics[:, :, 1:].max(axis=2)
    interval = np.percentile(gaps[1:], (2.5, 97.5), axis=0).T
    passed = (
        (gaps[0, :2] >= 0.01).all()
        and (interval[:2, 0] > 0).all()
        and gaps[0, 2] >= -0.02
    )
    expected = {
        "counts": counts,
        "totals": totals,
        "performance": metrics[0],
        "delta": gaps[0],
        "interval": interval,
        "passed": np.asarray(passed),
    }
    for key, value in expected.items():
        actual = np.asarray(z[key])
        kinds = "iu" if value.dtype.kind == "i" else value.dtype.kind
        if actual.shape != value.shape or actual.dtype.kind not in kinds:
            raise ValueError(f"Invalid layout for {key}")
        if key == "counts":
            if actual.dtype != np.float64:
                raise ValueError("Expected float64 totals for the mixed policy")
            # The reference may add thousands of fractional outcomes in a
            # different order. Apply the probability tolerance per trial.
            np.testing.assert_allclose(
                actual / totals[:, None],
                value / totals[:, None],
                atol=1e-12,
                rtol=0,
                err_msg=key,
            )
        elif value.dtype.kind == "f":
            np.testing.assert_allclose(actual, value, atol=1e-12, rtol=0, err_msg=key)
        else:
            np.testing.assert_array_equal(actual, value, err_msg=key)
    return expected
