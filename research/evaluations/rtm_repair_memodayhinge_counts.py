"""Reconstruct stale answers directly from individual report pairs."""

import numpy as np


def contexts(scores, indices, prior, truth, labels):
    """Count per item at each site before averaging the two possible worlds."""
    n = len(truth)
    if (
        not n
        or scores.shape != (2, 15, 3, 3, 16, 16)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Invalid score grid, twin history or label assignment")
    for route in (indices, prior):
        if (
            route.shape != (n, 3, 2, 4, 32)
            or route.dtype != np.uint8
            or (route > 8).any()
        ):
            raise ValueError("Invalid route")
        np.testing.assert_array_equal(route[..., :2, :], route[..., 2:, :])

    result = np.zeros((2, 3, 15, n, 16))
    arms = np.arange(15)[:, None, None, None]
    for site in range(32):
        ctx = site % 16
        side = (truth[:, :, site] < 0).astype(np.intp)
        target = labels[ctx].T[side]
        selected = np.where(arms == 11, prior[..., 1, site], indices[..., 1, site])
        bank, source = np.divmod(selected, 3)
        for model in range(2):
            positive = scores[model, arms, bank, source, ctx, :] > 0
            hits = np.count_nonzero(positive == target[:, None, :, :], axis=-1)
            result[model, ..., ctx] += hits.mean(-1).transpose(2, 0, 1)
    return result
