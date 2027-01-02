"""Plan two distinct diagnostic SKUs from public history and frozen predictions."""

import numpy as np


def _joint(a, h):
    """Integer mass by history, i, r, j, s, target offset and delivery day."""
    n = len(a)
    past, current, keep = np.indices((4, 4, 2)).reshape(3, -1)
    match = a == h[:, None]
    # A past match is nine times as likely as any one alternative day.
    # Staying with the past supplier is three times as likely as one switch.
    likelihood = np.where(match, 9, 1).prod(axis=2, dtype=np.int64)
    weight = likelihood[:, past] * np.where(past == current, 3, 1)
    days = np.where(
        (~match[:, past]) & (keep[None, :, None] == 1), h[:, None], a[:, current]
    )
    votes = np.zeros((n, 4, 4, 4, 4, 4, 4), dtype=np.int64)
    rows = np.arange(n)[:, None, None]
    for i, j in np.ndindex(4, 4):
        np.add.at(
            votes[:, i, :, j],
            (
                rows,
                days[:, :, i, None],
                days[:, :, j, None],
                np.arange(4),
                days[:, :, 4:],
            ),
            weight[..., None],
        )
    return votes, weight.sum(axis=1)


def _batch(a, h, item, predictions):
    n = len(a)
    rows = np.arange(n)
    ids = np.arange(4)
    votes, total = _joint(a, h)
    first = np.empty((n, 5), dtype=np.int64)
    second = np.empty((n, 5, 4), dtype=np.int64)
    correct = np.empty((n, 5), dtype=np.int64)

    # R8383 greedy policy. Marginalize over the response to a fixed second
    # SKU to get first-question scores for the entire four-target catalog.
    single = votes[:, :, :, 0].sum(axis=3)
    first[:, 0] = single.max(axis=-1).sum(axis=(2, 3)).argmax(axis=1)
    follow = votes[rows, first[:, 0]].max(axis=-1).sum(axis=(3, 4))
    follow[rows, :, first[:, 0]] = -1
    second[:, 0] = follow.argmax(axis=-1)

    # A zero-mass branch has four zero day counts, so argmax returns day 0.
    target = votes[rows, :, :, :, :, item - 4, :]
    best = target.argmax(axis=-1)
    bayes = target.max(axis=-1).sum(axis=4)
    correct[:, 0] = bayes[rows[:, None], first[:, :1], ids, second[:, 0]].sum(axis=1)

    # Each reader maximizes mass on its own frozen day, not the MAP day.
    # Optimize j after r, then aggregate over r before selecting i.
    own = np.take_along_axis(target, predictions, axis=-1).sum(axis=4)
    gain = np.concatenate((bayes[..., None], own), axis=-1)
    gain[:, ids, :, ids, :] = -1
    by_first = gain.max(axis=3).sum(axis=2)
    first[:, 1:] = by_first.argmax(axis=1)
    second[:, 1:] = gain.argmax(axis=3)[rows[:, None], first[:, 1:], :, ids]
    correct[:, 1:] = by_first.max(axis=1)
    return first, second, best, correct / total[:, None], total


def solve(a, h, item, predictions):
    """Return public greedy, target MAP and three reader-specific plans.

    The frozen predictions are indexed by i, r, j, s and reader (internal,
    external, direct). No realized receipt is needed. All ties use the
    lowest available index. The common greedy plan is valued on the chosen
    item using the Bayes prediction, not on all four target SKUs.
    """
    a, h, item, predictions = map(np.asarray, (a, h, item, predictions))
    if a.ndim != 3 or a.shape[1:] != (4, 8):
        raise ValueError("Expected an eight-SKU catalog for four suppliers")
    n = len(a)
    for values, shape, lower, upper in (
        (a, (n, 4, 8), 0, 3),
        (h, (n, 8), 0, 3),
        (item, (n,), 4, 7),
        (predictions, (n, 4, 4, 4, 4, 3), 0, 3),
    ):
        if (
            values.shape != shape
            or values.dtype.kind not in "iu"
            or (values < lower).any()
            or (values > upper).any()
        ):
            raise ValueError("Unexpected history, target or prediction table")

    result = {
        "first": np.empty((n, 5), dtype=np.int64),
        "second": np.empty((n, 5, 4), dtype=np.int64),
        "best": np.empty((n, 4, 4, 4, 4), dtype=np.int64),
        "value": np.empty((n, 5), dtype=np.float64),
        "total": np.empty(n, dtype=np.int64),
    }
    for start in range(0, n, 128):
        block = slice(start, start + 128)
        arrays = _batch(a[block], h[block], item[block], predictions[block])
        for out, value in zip(result.values(), arrays, strict=True):
            out[block] = value
    return result
