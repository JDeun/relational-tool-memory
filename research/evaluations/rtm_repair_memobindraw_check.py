"""Independent replay of R8299 permission gates and action readers."""

import numpy as np


def _validate(flags, active, direct, target, template):
    for values, shape in (
        (flags, (128, 2, 2, 4)),
        (active, (128, 2)),
        (direct, (128, 11)),
    ):
        if values.shape != shape or values.dtype.kind != "b":
            raise ValueError("Unexpected decision axes or dtype")
    if (
        target.shape != (128,)
        or target.dtype.kind not in "biu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Expected binary targets")
    if (
        template.shape != (128,)
        or template.dtype.kind not in "iu"
        or not np.isin(template, np.arange(12)).all()
    ):
        raise ValueError("Expected bilingual template numbers")
    size = np.bincount(template.astype(int), minlength=12)
    if not np.isin(size, (10, 12)).all():
        raise ValueError("Unbalanced bilingual template sizes")
    return size * 2


def check(flags, active, direct, target, template, z):
    """Rebuild every reported statistic from one backbone's binary decisions."""
    flags, active, direct, target, template = map(
        np.asarray, (flags, active, direct, target, template)
    )
    sizes = _validate(flags, active, direct, target, template)
    # The first column checks both permissions alone. The next twelve
    # require a correct tool answer as well. Keep both orders in one family.
    groups = np.zeros((12, 4, 13), np.int64)
    for request, family in enumerate(template):
        eligible = flags[request, :, 1] > flags[request, :, 0]
        correct = np.ones((2, 13), np.int64)
        correct[:, 1] = active[request] == target[request]
        correct[:, 2:] = direct[request] == target[request]
        groups[family] += eligible.T @ correct
    totals = groups.sum(axis=0)

    # Preserve a separate signed gap to each competitor until after pooling.
    # All four permission gates can be combined with each direct reader.
    gaps = (
        groups[:, :1, 0] - groups[:, 1:, 0],
        groups[:, :1, 1] - groups[:, 1:, 1],
        groups[:, :1, 1] - groups[:, :, 2:].reshape(12, 44),
    )
    draw = np.random.default_rng(829904).integers(12, size=(4096, 12))
    denominator = sizes[draw].sum(axis=1)
    delta = np.empty(3)
    interval = np.empty((3, 2))
    for j, rivals in enumerate(gaps):
        delta[j] = rivals.sum(axis=0).min() / sizes.sum()
        sample = rivals[draw].sum(axis=1).min(axis=1) / denominator
        interval[j] = np.percentile(sample, (2.5, 97.5))
    result = {
        "pairs": totals[:, 0],
        "task": totals[:, 1:],
        "delta": delta,
        "interval": interval,
        "passes": (delta >= 0.02) & (interval[:, 0] > 0),
    }
    for key, expected in result.items():
        actual = np.asarray(z[key])
        if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
            raise AssertionError(f"Invalid {key} shape or type")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, expected, atol=1e-12, rtol=0, err_msg=key
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=key)
    return result
