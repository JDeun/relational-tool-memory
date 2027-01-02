"""Independently count stale answers at all 32 sites under six trust rules."""

import numpy as np


def contexts(scores, indices, truth, labels):
    """Pair the two sites per context and average the two possible worlds."""
    n = len(truth)
    if (
        not n
        or scores.shape != (2, 24, 3, 3, 16, 16)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or indices.shape != (6, n, 3, 2, 4, 32)
        or indices.dtype != np.uint8
        or (indices > 8).any()
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Expected FP32 scores, six valid routes and paired labels")

    # The past-only arm uses its own route. Five additional comparisons reuse
    # the candidate's score grid with each alternative route in turn.
    arms = np.array([*range(24), 0, 0, 0, 0, 0])[:, None, None, None]
    rules = np.array([0] * 24 + [1, 2, 3, 4, 5])
    rules[12] = 3
    result = np.zeros((2, 3, 29, n, 16), np.float64)
    for site in range(32):
        ctx = site % 16
        side = (truth[:, None, :, site] < 0).astype(np.intp)
        paths = indices[rules, :, :, :, 1, site]
        answers = scores[..., ctx, :].reshape(2, 24, 9, 16) > 0
        hits = (answers[..., None] == labels[ctx]).sum(-2)
        # Model, comparison, history, correlation, twin.
        selected = hits[:, arms, paths, side]
        result[..., ctx] += selected.mean(-1).transpose(0, 3, 1, 2)
    return result
