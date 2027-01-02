"""Rebuild confidence-scaled directions and count paired answers by site."""

import numpy as np


def routes(old, independent, joint, primary):
    """Keep the selected bank fixed while varying evidence and write strength."""
    n = len(old)
    shape = (n, 3, 2, 4, 32)
    if (
        not n
        or old.shape != (n, 32)
        or not np.isin(old, (-1, 1)).all()
        or primary.shape != shape
        or primary.dtype != np.uint8
        or (primary > 8).any()
    ):
        raise ValueError("Expected signed history and a bank/source code in 0..8")
    for p in (independent, joint):
        if p.shape != shape or p.dtype != np.float64 or not ((0 <= p) & (p <= 1)).all():
            raise ValueError("Expected aligned FP64 flip probabilities in [0, 1]")

    h = old[:, None, None, None, :].astype(np.int8)

    # Round the signed offset, preserving half-to-even ties in either direction.
    def offset(p):
        return h * np.rint((1 - 2 * p) * 4).astype(np.int8)

    scaled = offset(joint)
    direction = h * np.sign(0.5 - joint).astype(np.int8)
    bank, source = np.divmod(primary.astype(np.int8), 3)
    changes = np.stack(
        (
            scaled,
            direction * 2,
            direction * 4,
            offset(independent),
            (source - 1) * 2,
            -scaled,
        )
    )
    return (9 * bank + 4 + changes).astype(np.uint8)


def contexts(scores, indices, truth, labels):
    """Sum the two sites for each context and average the two stale twins."""
    n = len(truth)
    if (
        not n
        or scores.shape != (2, 7, 3, 9, 16, 16)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or indices.shape != (6, n, 3, 2, 4, 32)
        or indices.dtype != np.uint8
        or (indices > 26).any()
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Expected FP32 scores, six routes and paired labels")

    arms = np.array([*range(7), 0, 0, 0, 0, 0])[:, None, None, None]
    rules = np.array([0] * 7 + [1, 2, 3, 4, 5])
    result = np.zeros((2, 3, 12, n, 16), np.float64)
    for site in range(32):
        ctx = site % 16
        side = (truth[:, None, :, site] < 0).astype(np.intp)
        bank, tick = np.divmod(indices[rules, :, :, :, 1, site], 9)
        yes = scores[..., ctx, :] > 0
        hits = (yes[..., None] == labels[ctx]).sum(-2)
        selected = hits[:, arms, bank, tick, side]
        result[..., ctx] += selected.mean(-1).transpose(0, 3, 1, 2)
    return result
