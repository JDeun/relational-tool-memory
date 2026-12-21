"""R7146. Independent integer counts for the centered, capped, gated write."""

import numpy as np

_SINGLE = (0, 2, 3, 5, 48, 49, 50)
_DIRECT = (0, 1, *range(6, 28), 32, *range(35, 43))
_AFTER = (*range(28, 32), *range(43, 47), *range(51, 55))
_MINIMUM_PP = np.array([3, 1, 1, 1, 1, 1, 1, 1, 1])


def _gaps(points):
    """Select the best controls separately for each model and retained subset."""
    comparisons = [points[..., k] for k in _SINGLE]
    comparisons.extend(points[..., pool].max(-1) for pool in (_DIRECT, _AFTER))
    return points[..., 47, None] - np.stack(comparisons, axis=-1)


def totals(choice, index, passed):
    """Return full, stratified and omitted-group scores plus adoption decisions."""
    if (
        choice.shape != (2, 55, 128)
        or choice.dtype.kind not in "iu"
        or not np.isin(choice, (-1, 0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid choices or restoration flags")
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], np.arange(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid request assignments")
    group, language, side = index.astype(np.int64).T
    if not np.array_equal(np.sort(2 * group + language), np.repeat(np.arange(16), 8)):
        raise ValueError("Expected eight requests for each operation and language")

    # The entry for each ticket is twice its accuracy, including one for a tie.
    points = 1 + choice.astype(np.int64) * (1 - 2 * side)
    by_group = np.einsum("bmt,gt->gbm", points, group == np.arange(8)[:, None])
    by_language = np.einsum("bmt,lt->lbm", points, language == np.arange(2)[:, None])
    full = points.sum(-1)
    delta = _gaps(full)
    leave = _gaps(full - by_group)
    accepted = (100 * delta >= 256 * _MINIMUM_PP) & (leave > 0).all(0) & passed[:, None]
    both = accepted.all(0)
    return {
        "mean": full / 256,
        "group": by_group / 32,
        "language": by_language / 128,
        "delta": delta / 256,
        "leave": leave / 224,
        "accepted": accepted,
        "both": both,
        "adopt": np.asarray(both.all()),
    }
