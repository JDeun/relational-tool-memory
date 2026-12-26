"""Independent per-backbone reconstruction of R8350, R8356 and R8359."""

import numpy as np


def _binary(values, shape):
    x = np.asarray(values)
    if x.shape != shape or x.dtype.kind != "b":
        raise ValueError(f"Expected binary outcomes of shape {shape}")
    return x


def _copies(group, seed):
    """Original batch followed by the multiplicity of every request per draw."""
    group = np.asarray(group)
    if (
        group.shape != (256,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(32), 8))
    ):
        raise ValueError("Expected eight requests for each of 32 expression groups")
    draws = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    frequencies = np.ones((4097, 16), dtype=np.int16)
    for family in range(16):
        stratum, local = divmod(family, 8)
        frequencies[1:, family] = (draws[:, stratum] == local).sum(axis=1)
    return frequencies[:, group % 16]


def _contrasts(totals, groups, denominator):
    # The smallest signed lead in each set is the comparison to its best arm.
    leads = totals[:, :1] - totals[:, 1:]
    gaps = (
        np.column_stack(
            [leads[:, first - 1 : last].min(axis=1) for first, last in groups]
        )
        / denominator
    )
    bounds = np.percentile(gaps[1:], (2.5, 97.5), axis=0).T
    return gaps[0], bounds, (gaps[0] >= 0.02) & (bounds[:, 0] > 0)


def _verify(z, expected):
    for key, value in expected.items():
        want = np.asarray(value)
        actual = np.asarray(z[key])
        if actual.shape != want.shape or actual.dtype != want.dtype:
            raise AssertionError(f"Unexpected shape or type for {key}")
        if want.dtype.kind == "f":
            np.testing.assert_allclose(actual, want, rtol=0, atol=1e-12, err_msg=key)
        else:
            np.testing.assert_array_equal(actual, want, err_msg=key)
    return expected


def main(success, group, preserved, z):
    """Check the single-rule write against internal and direct readers."""
    success = _binary(success, (256, 10))
    preserved = _binary(preserved, ())
    totals = _copies(group, 835004) @ success.astype(np.int64)
    delta, interval, passed = _contrasts(
        totals, [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 9)], 256
    )
    improved = preserved & passed[:4].all()
    return _verify(
        z,
        {
            "counts": totals[0],
            "delta": delta,
            "interval": interval,
            "improved": improved,
            "internal": improved & passed[5],
        },
    )


def trust(success, group, z):
    """Replay the nine-to-one scenario mixture and its fixed-policy sensitivities."""
    success = _binary(success, (256, 2, 7))
    counts = np.count_nonzero(success, axis=0)
    weighted = 9 * success[:, 0].astype(np.int64) + success[:, 1]
    totals = _copies(group, 835604) @ weighted
    delta, interval, passed = _contrasts(totals, [(1, 3), (4, 6)], 2560)
    sensitivity = np.array([[4, 0], [3, 1], [2, 2], [0, 4]]) @ counts / 1024
    loss = (counts[0, 1] - counts[0, 0]) / 256
    improved = passed[0] & (loss <= 0.02)
    return _verify(
        z,
        {
            "counts": counts,
            "expected": totals[0] / 2560,
            "sensitivity": sensitivity,
            "loss": loss,
            "delta": delta,
            "interval": interval,
            "improved": improved,
            "internal": improved & passed[1],
        },
    )


def budget(gap, one, two, group, z):
    """Reassign 64 checks within each multiset of 256 requests."""
    gap = np.asarray(gap)
    if (
        gap.shape != (256, 3)
        or gap.dtype != np.float64
        or not np.isfinite(gap).all()
        or (gap < 0).any()
    ):
        raise ValueError("Expected three finite nonnegative gaps per request")
    one = _binary(one, (256, 4))
    two = _binary(two, (256, 4))
    copies = _copies(group, 835904)
    baseline = copies @ one.astype(np.int16)
    correction = two.astype(np.int16) - one.astype(np.int16)

    def allocated(key):
        order = np.lexsort((np.arange(256), key))
        # Each copy occupies one slot. Partial allocation is possible where
        # copies of a single request straddle the 64th position.
        ends = np.cumsum(copies[:, order], axis=1, dtype=np.int16)
        used = np.diff(np.minimum(ends, 64), axis=1, prepend=np.int16(0))
        return baseline + used @ correction[order]

    joint = allocated(gap[:, 0])
    reverse = allocated(-gap[:, 0])
    hidden = allocated(gap[:, 1])
    char = allocated(gap[:, 2])
    uniform = baseline[:, 0] + copies @ correction[:, 0] / 4
    totals = np.column_stack(
        (
            joint[:, 0],
            uniform,
            reverse[:, 0],
            hidden[:, 0],
            char[:, 0],
            joint[:, 1],
            hidden[:, 2],
            char[:, 3],
        )
    )
    delta, interval, passed = _contrasts(
        totals, [(1, 1), (2, 2), (3, 3), (4, 4), (5, 7)], 256
    )
    return _verify(
        z,
        {
            "counts": totals[0],
            "delta": delta,
            "interval": interval,
            "improved": passed[:2].all(),
            "combined": passed[:4].all(),
            "internal": passed.all(),
        },
    )
