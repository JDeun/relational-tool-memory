"""Independent R8349 check of paired selective-audit performance."""

import numpy as np


def check(success, group, z):
    """Recompute the registered contrasts for one model in integer mass units."""
    success, group = map(np.asarray, (success, group))
    if success.shape != (128, 2, 10) or success.dtype.kind != "b":
        raise ValueError("Expected two delivery outcomes and ten policies per request")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight requests in each of sixteen language groups")

    counts = np.count_nonzero(success, axis=0)
    # Each wording contributes four units of probability mass, three to
    # correct delivery and one to reversal. Resample both languages together.
    units = 3 * success[:, 0].astype(np.int64) + success[:, 1]
    expected = units.sum(axis=0) / 512
    draws = np.random.default_rng(834704).integers(8, size=(4096, 8))
    multiplicity = np.zeros((4096, 8), dtype=np.int64)
    np.add.at(multiplicity, (np.arange(4096)[:, None], draws), 1)
    sampled = multiplicity[:, group % 8] @ units
    delta = np.empty(2)
    interval = np.empty((2, 2))
    for j, rivals in enumerate((slice(1, 4), slice(4, 10))):
        delta[j] = expected[0] - expected[rivals].max()
        lead = sampled[:, 0] - sampled[:, rivals].max(axis=1)
        interval[j] = np.percentile(lead, [2.5, 97.5]) / 512
    passes = (delta >= 0.02) & (interval[:, 0] > 0)
    result = {
        "counts": counts,
        "expected": expected,
        "delta": delta,
        "interval": interval,
        "improved": passes[0],
        "internal": passes.all(),
    }
    for name, value in result.items():
        actual = np.asarray(z[name])
        if actual.shape != value.shape or actual.dtype.kind != value.dtype.kind:
            raise ValueError(f"Invalid layout for {name}")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(actual, value, rtol=0, atol=1e-12, err_msg=name)
        else:
            np.testing.assert_array_equal(actual, value, err_msg=name)
    return result
