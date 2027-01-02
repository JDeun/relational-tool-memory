"""Independent threshold enumeration and disjoint-pair audit of constant offsets."""

import numpy as np


def _violations(scores, labels):
    """Match each ascending negative to the smallest unmatched eligible positive."""
    positive = np.sort(np.where(labels, scores, np.inf), axis=1)
    negative = np.sort(np.where(labels, np.inf, scores), axis=1)
    rows = np.arange(len(scores))
    matched = np.zeros(len(scores), dtype=np.int64)
    for limit in negative.T:
        # If the smallest remaining positive is too large, no match is possible.
        # Otherwise any displaced positive still fits a later, larger negative.
        matched += np.isfinite(limit) & (positive[rows, matched] <= limit)
    return matched


def _audit_chunk(scores, goal, truth, bounds):
    b, width = scores.shape
    n = truth.shape[1]
    p = width - n
    budgets = np.arange(p + 1, dtype=np.int64)

    # A threshold below every score gives the first row. Use each actual score
    # as a strict threshold, so tied scores always move together.
    answers = np.empty((b, width + 1, width), dtype=np.bool_)
    answers[:, 0] = True
    np.greater(scores[:, None, :], scores[:, :, None], out=answers[:, 1:])
    past = goal[:, :p]
    changes = np.count_nonzero(answers[:, :, :p] != past[:, None, :], axis=2)
    allowed = changes[:, None, :] <= budgets[None, :, None]
    if not np.array_equal(changes.min(axis=1), _violations(scores[:, :p], past)):
        raise ValueError("Past error differs from disjoint-pair bound")

    for column, target in ((0, goal[:, p:]), (2, truth)):
        errors = np.count_nonzero(answers[:, :, p:] != target[:, None, :], axis=2)
        low = np.where(allowed, errors[:, None, :], n + 1).min(axis=2)
        high = np.where(allowed, errors[:, None, :], -1).max(axis=2)
        low[high == -1] = -1
        if not np.array_equal(low, bounds[:, :, column]) or not np.array_equal(
            high, bounds[:, :, column + 1]
        ):
            raise ValueError(
                f"Incorrect threshold bounds in columns {column},{column + 1}"
            )

        # At k=p all thresholds are admissible. Over valid k the joint minimum
        # is attained at the actual past error count of an optimal threshold.
        if not np.array_equal(low[:, -1], _violations(scores[:, p:], target)):
            raise ValueError("New error differs from disjoint-pair bound")
        joint = np.where(low >= 0, budgets + low, width + 1).min(axis=1)
        combined = np.concatenate((past, target), axis=1)
        if not np.array_equal(joint, _violations(scores, combined)):
            raise ValueError("Combined error differs from disjoint-pair bound")


def audit(scores, goal, truth, bounds):
    """Verify every old-answer budget for agreement and correctness separately."""
    for x, dtype, rank in (
        (scores, np.float64, 2),
        (goal, np.bool_, 2),
        (truth, np.bool_, 2),
        (bounds, np.int64, 3),
    ):
        if not isinstance(x, np.ndarray) or x.dtype != dtype or x.ndim != rank:
            raise ValueError("Invalid offset audit input type or rank")
    b, width = scores.shape
    n = truth.shape[1]
    p = width - n
    if (
        min(b, p, n) < 1
        or goal.shape != scores.shape
        or truth.shape[0] != b
        or bounds.shape != (b, p + 1, 4)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite scores and paired old and new observations")
    # Bound the memory occupied by the threshold-by-observation comparisons.
    step = max(1, min(32768, 2**20 // (width + 1) ** 2))
    for start in range(0, b, step):
        block = slice(start, start + step)
        _audit_chunk(scores[block], goal[block], truth[block], bounds[block])
