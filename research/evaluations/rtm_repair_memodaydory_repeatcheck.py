"""Independent audit of paired context differences in one or two panels."""

import numpy as np


def _tail(gaps):
    # Coefficients count signed sums, shifted by the sum of absolute gaps.
    # A zero gap contributes two distinct assignments at the same power.
    ways = np.ones(1, dtype=np.int64)
    for gap in gaps:
        shift = 2 * abs(int(gap))
        next_ways = np.zeros(len(ways) + shift, dtype=np.int64)
        next_ways[: len(ways)] += ways
        next_ways[shift:] += ways
        ways = next_ways
    totals = np.arange(len(ways)) - len(ways) // 2
    tail = ways[np.abs(totals) >= abs(gaps.sum())].sum()
    return int(tail) / (1 << len(gaps))


def _interval(deltas):
    panels = len(deltas)
    draws = np.random.default_rng(976801).integers(8, size=(8192, panels, 8))
    # Count how many times each context contributes to each replicate.
    bins = draws.reshape(-1, 8) + 8 * np.arange(8192 * panels)[:, None]
    freq = np.bincount(bins.ravel(), minlength=8192 * panels * 8)
    totals = freq.reshape(8192, -1) @ deltas.ravel()
    return np.quantile(totals, [0.025, 0.975], method="linear")


def verify(deltas, stats):
    """Verify total hit differences, sign counts, deletion range and uncertainty."""
    x = np.asarray(deltas)
    if (
        x.shape not in ((1, 8), (2, 8))
        or x.dtype.kind not in "iu"
        or int(x.min()) < -8
        or int(x.max()) > 8
    ):
        raise ValueError("Expected one or two panels of eight integer gaps in -8..8")
    x = x.astype(np.int64)
    gaps = x.ravel()
    net = int(gaps.sum())
    wins = int((gaps > 0).sum())
    losses = int((gaps < 0).sum())
    expected = {
        "net": net,
        "counts": [wins, len(gaps) - wins - losses, losses],
        "omit": [net - int(gaps.max()), net - int(gaps.min())],
        "p": _tail(gaps),
        "ci": _interval(x),
    }
    for key, value in expected.items():
        actual = np.asarray(stats[key])
        kind = "iu" if key in ("net", "counts", "omit") else "iuf"
        if actual.shape != np.shape(value) or actual.dtype.kind not in kind:
            raise ValueError(f"Invalid {key} in repeat summary")
        np.testing.assert_allclose(
            actual, value, rtol=0, atol=1e-12, equal_nan=False, err_msg=key
        )
    return True
