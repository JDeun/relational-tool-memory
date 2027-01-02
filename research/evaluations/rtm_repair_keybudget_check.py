"""R7410. Independently reconstruct the two-forward alternatives in canonical order."""

import numpy as np


def _vote(margin):
    return np.where(abs(margin) <= 1e-12, 0, np.sign(margin)).astype(np.int8)


def rebuild(logits, selected, old_votes):
    """Return test votes by event, sampled display, requested key and method."""
    logits, selected, old_votes = map(np.asarray, (logits, selected, old_votes))
    if (
        logits.shape != (25, 320, 2)
        or logits.dtype.kind not in "fiu"
        or not np.isfinite(logits).all()
        or selected.shape != ()
        or selected.dtype.kind not in "iu"
        or not 0 <= int(selected) < 9
        or old_votes.shape != (160, 2, 9)
        or not np.isin(old_votes, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid copy stage, logits, or previous votes")
    start = 3 + 2 * int(selected)
    # On display one, B denotes the original first action. Align both
    # displays before computing either kind of two-forward comparison.
    values = logits.astype(float).reshape(25, 160, 2, 2)
    first = values[:, :, 0, 0] - values[:, :, 0, 1]
    second = values[:, :, 1, 1] - values[:, :, 1, 0]
    canonical = np.stack((first, second), axis=-1)
    votes = np.empty((128, 2, 2, 6), np.int8)
    for stage, old, method in ((start, 3, 1), (1, 1, 5)):
        paired = _vote(canonical[stage : stage + 2].sum(-1).T)
        if not np.array_equal(paired, old_votes[..., old]):
            raise ValueError("Previous paired prediction disagrees with raw margins")
        votes[..., method] = paired[32:, None, :]
    votes[..., 4] = old_votes[32:, None, :, 2]
    for stage, method in ((start, 0), (23, 2), (1, 3)):
        # Keep the two display choices separate. Each sees both keys.
        contrast = _vote(canonical[stage, 32:] - canonical[stage + 1, 32:])
        votes[..., 0, method] = contrast
        votes[..., 1, method] = -contrast
    return votes
