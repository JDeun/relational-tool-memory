"""Independent calibration of write magnitude from frozen reader decisions."""

import numpy as np


def fit(scores, prob, labels):
    """Sum hits for both signs, conditional on which report is correct.

    Output axes are model, arm, bank, relevance bin, magnitude, and whether
    the chosen report (0) or the opposite report (1) determines the answer.
    A neutral prediction is counted for each possible choice of report.
    """
    if (
        scores.shape != (2, 2, 7, 3, 9, 16, 16)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or prob.shape != (2, 2, 16, 16)
        or prob.dtype != np.float64
        or not ((0 <= prob) & (prob <= 1)).all()
        or labels.shape != (2, 16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Expected two aligned finite panels and binary answers")

    out = np.zeros((2, 7, 3, 4, 5, 2), dtype=np.int64)
    for model in range(2):
        # Select examples along panel, context and item before aggregating.
        predictions = (scores[:, model] > 0).transpose(0, 4, 5, 1, 2, 3)
        bins = np.minimum(np.floor(4 * prob[:, model]), 3)
        for b in range(4):
            members = bins == b
            answers = labels[members][:, None, None, None, :]
            grid = predictions[members]
            for sign in (1, -1):
                # Reverse both tick traversal and the side labels together.
                hits = grid[..., 4::sign, None] == answers[..., ::sign]
                out[model, :, :, b] += hits.sum(axis=0)
    return out


def select(counts, prob):
    """Choose the smallest near-optimal magnitude at each source confidence."""
    prob = np.asarray(prob)
    if (
        counts.shape != (2, 7, 3, 4, 5, 2)
        or counts.dtype != np.int64
        or (counts < 0).any()
        or prob.dtype != np.float64
        or not ((0.5 <= prob) & (prob <= 1)).all()
    ):
        raise ValueError(
            "Expected nonnegative hit counts and FP64 confidence in [0.5,1]"
        )
    correct, opposite = counts.astype(float).reshape(-1, 5, 2).transpose(2, 0, 1)
    p = prob.reshape(-1)
    utility = opposite[..., None] + (correct - opposite)[..., None] * p
    regret = utility.max(axis=1, keepdims=True) - utility
    magnitude = np.argmax(regret <= 1e-10, axis=1).astype(np.uint8)
    magnitude[:, p == 0.5] = 0
    return magnitude.reshape(*counts.shape[:-2], *prob.shape)
