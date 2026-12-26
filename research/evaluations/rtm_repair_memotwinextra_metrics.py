"""R8344. Compare allocations of 32 additional checks among 128 requests."""

import numpy as np


def _margins(margin):
    margin = np.asarray(margin)
    if (
        margin.shape != (128, 4)
        or margin.dtype != np.float64
        or not np.isfinite(margin).all()
        or (margin < 0).any()
    ):
        raise ValueError("Expected four finite nonnegative float64 gaps per request")
    return margin


def _selected(margin, rows):
    # Rows in each draw are in original index order. Stable sorting keeps
    # each copy as a separate budget item and breaks ties by original ID.
    for col, sign in ((0, 1), (0, -1), (1, 1), (2, 1), (3, 1)):
        rank = np.argsort(sign * margin[rows, col], axis=1, kind="stable")
        yield np.take_along_axis(rows, rank[:, :32], axis=1)


def select(margin):
    """Flag joint low, joint high, mean low, query low and character low."""
    chosen = np.zeros((128, 5), dtype=bool)
    for column, indices in enumerate(_selected(_margins(margin), np.arange(128)[None])):
        chosen[indices[0], column] = True
    return chosen


def metrics(margin, one, two, group):
    """Reallocate the fixed budget on every paired bilingual resample."""
    margin = _margins(margin)
    one, two, group = map(np.asarray, (one, two, group))
    for values in (one, two):
        if values.shape != (128, 5) or values.dtype.kind != "b":
            raise ValueError("Expected five binary outcomes per request")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight requests per language and wording family")
    draws = np.random.default_rng(834404).integers(8, size=(4096, 8))
    freq = np.eye(8, dtype=np.int64)[draws].sum(axis=1)
    copies = np.vstack((np.ones(128, dtype=np.int64), freq[:, group % 8]))
    rows = np.repeat(np.tile(np.arange(128), len(copies)), copies.ravel()).reshape(
        -1, 128
    )

    base = copies @ one.astype(np.float64)
    gain = two.astype(np.float64) - one
    totals = np.empty((len(rows), 7), dtype=np.float64)
    # A uniform fixed-size sample includes every occurrence with probability 1/4.
    totals[:, 1] = base[:, 0] + 0.25 * (copies @ gain[:, 0])
    joint, reverse, *others = _selected(margin, rows)
    totals[:, 0] = base[:, 0] + gain[joint, 0].sum(axis=1)
    totals[:, 2] = base[:, 0] + gain[reverse, 0].sum(axis=1)
    for method, selected in enumerate((joint, *others), start=1):
        totals[:, method + 2] = base[:, method] + gain[selected, method].sum(axis=1)

    controls = np.column_stack((totals[:, 1:3], totals[:, 3:].max(axis=1)))
    gaps = (totals[:, :1] - controls) / 128
    interval = np.quantile(gaps[1:], (0.025, 0.975), axis=0).T
    passed = (gaps[0] >= 0.02) & (interval[:, 0] > 0)
    return {
        "counts": totals[0],
        "delta": gaps[0],
        "interval": interval,
        "improved": passed[:2].all(),
        "internal": passed.all(),
    }
