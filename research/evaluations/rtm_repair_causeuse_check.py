"""R7164. Replay memory corrections under two potentially dependent inspections."""

import numpy as np
from rtm_repair_orientfit_check import features
from rtm_repair_orientuse_check import _bank
from rtm_repair_reliant_audit import _read

_WORLDS = ((1, 1), (-1, -1), (-1, 1), (1, -1))
_EPS = 1e-12


def _corrections(q, original, v, b, t, copy):
    """Score the four hypotheses in units of 1/5 and 1/25 for one and two calls."""
    first = original[v] * (1 - 2 * b)
    second = original[1 - v] * (1 - 2 * t)
    weights = np.empty((17, 6, 4, 16))
    for i, candidate in enumerate(_WORLDS):
        hit = candidate[v] == first
        other = candidate[1 - v] == second
        count = (7 if i == 0 else 1) * (4 if hit else 1)
        agreement = q if i < 2 else 1 - q
        weights[:, 0, i] = count * agreement
        independent = 4 if other else 1
        copied = 5 if hit == other else 0
        # At c=1 both surviving hypotheses have the same agreement factor.
        # Cancel it before normalizing, including at sigmoid saturation.
        prior = np.where(copy == 1, 1.0, agreement)
        weights[:, 1:, i] = count * prior * ((1 - copy) * independent + copy * copied)

    total = weights.sum(axis=2)
    if not np.isfinite(total).all() or (total <= 0).any():
        raise ValueError("Invalid posterior mass")
    # Each marginal independently decides whether to keep its original sign.
    left = (weights[:, :, 0] + weights[:, :, 3]) / total >= 0.5 - _EPS
    right = (weights[:, :, 0] + weights[:, :, 2]) / total >= 0.5 - _EPS
    positive_left = left == (original[0] == 1)
    positive_right = right == (original[1] == 1)
    return np.where(
        positive_left, np.where(positive_right, 0, 3), np.where(positive_right, 2, 1)
    )


def reconstruct(data, fixed, alpha, estimate):
    """Return agreement probabilities, corrected labels, and votes by corrected state."""
    gram = _read(data, "gram", (16, 4, 4, 4))
    alpha = np.asarray(alpha, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    if alpha.shape != (12,) or not np.isfinite(alpha).all():
        raise ValueError("Expected twelve finite coefficients")
    if (
        estimate.shape != (2, 17)
        or not np.isfinite(estimate).all()
        or ((estimate < 0) | (estimate > 1)).any()
    ):
        raise ValueError("Invalid copy probability estimates")

    logits = np.prod(_WORLDS, axis=1)[:, None] * (features(gram) @ alpha)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite agreement logit")
    q = np.exp(-np.logaddexp(0.0, -logits))
    copy = np.empty((17, 5, 1))
    copy[:, :3, 0] = (0, 0.5, 1)
    copy[:, 3:, 0] = estimate.T
    state = np.empty((17, 4, 2, 2, 2, 7, 16), dtype=np.int8)
    for w, v, b, t in np.ndindex(4, 2, 2, 2):
        state[:, w, v, b, t, 0] = w
        state[:, w, v, b, t, 1:] = _corrections(q[w], _WORLDS[w], v, b, t, copy)

    readers = _read(fixed, "readers", (6, 12, 128))
    bank = np.empty((2, 4, 25, 128), np.int8)
    bank[:, :, :23] = _bank(fixed, readers, True)[:, :4]
    for channel, key in enumerate(("residual", "late"), 23):
        votes = _read(fixed, key, (2, 8, 128))
        if not np.isin(votes, (-1, 0, 1)).all():
            raise ValueError(f"Invalid {key} votes")
        bank[:, :, channel] = votes[:, :4]
    return q, state, bank
