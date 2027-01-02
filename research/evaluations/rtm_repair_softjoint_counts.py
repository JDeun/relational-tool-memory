"""R7167. Integer comparisons for fixed, independent and joint correction."""

import numpy as np
from rtm_repair_causeuse_counts import _ERRORS, _PRIORS, _UNIT


def _contrasts(points):
    """Select strongest controls on pooled counts within the retained subset."""
    target = points[..., 2, 23]
    controls = np.stack(
        [
            points[..., 0, 23],
            points[..., 1, 23],
            points[..., 0].max(-1),
            points[..., 24].max(-1),
            points[..., 1:23].max((-2, -1)),
        ],
        axis=-1,
    )
    # Match each reader to itself before selecting the largest direct gain.
    gain = points[..., 2, :] - points[..., 1, :]
    other = np.stack([gain[..., 24], gain[..., 1:23].max(-1)], axis=-1)
    return np.concatenate(
        [target[..., None] - controls, gain[..., 23, None] - other], axis=-1
    )


def totals(decision, index, passed):
    """Return conditional accuracies, seven gaps, omission checks and gates."""
    if (
        decision.shape != (2, 4, 2, 2, 2, 3, 25, 128)
        or decision.dtype.kind not in "iu"
        or not np.isin(decision, (-1, 0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid decisions or restoration flags")
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid request assignment")
    group, lang, side = index.astype(np.int64).T
    if not (np.bincount(2 * group + lang, minlength=16) == 8).all():
        raise ValueError("Expected eight tickets per operation and language")

    # A hit scores two points and a tie one. Sum the two equiprobable
    # inspection orders before applying world and joint error frequencies.
    points = 2 + decision.sum(axis=2, dtype=np.int64) * (1 - 2 * side)
    groups = np.einsum("...u,gu->g...", points, np.arange(8)[:, None] == group)
    weights = np.einsum("iw,cbt->icwbt", _PRIORS, _ERRORS)
    counts = np.einsum("icwbt,gmwbtpr->gicmpr", weights, groups)
    conditional = counts.sum(axis=0)
    pooled = conditional.sum(axis=1)
    delta = _contrasts(pooled)
    leave = _contrasts(pooled - counts.sum(axis=2))
    unit = 2 * _UNIT * len(_ERRORS)
    # Each count unit exceeds 1e-12 of the final rate, so the inclusive
    # percentage-point bound and strict omission test are exact in integers.
    accepted = (
        (100 * delta[0] >= 128 * unit) & (leave[:, 0] > 0).all(axis=0) & passed[:, None]
    )
    return {
        "mean": conditional / (2 * _UNIT * 128),
        "delta": delta / (unit * 128),
        "leave": leave / (unit * 112),
        "accepted": accepted,
        "both": accepted.all(0),
    }
