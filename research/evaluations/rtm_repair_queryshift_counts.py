"""R7257. Independent group scores for clean and selectively inspected records."""

import numpy as np
from rtm_repair_gainpair_counts import rates

_DIRECT = (*range(1, 23), *range(25, 44), *range(49, 149))
_TARGETS = (13, 45, 46, 149, 151)
_EPS = 1e-12


def audit(index, bank, state, mass, passed):
    """Score per operation, then reselect direct controls after every omission."""
    index, bank, passed = map(np.asarray, (index, bank, passed))
    if (
        bank.shape != (2, 4, 395, 128)
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Expected all 395 readers and two physical checks")

    # R7215 integrates integer half-points and counts the two languages together.
    # Choose the primary world mixture and average the five persistence values.
    selected = rates(index, bank, state, mass)[:, 0].mean(1)
    truth = np.where(index[:, 2] == 0, 1, -1)
    votes = bank[:, 0]
    points = (votes == truth) * 2 + (votes == 0)
    clean = np.stack([points[..., index[:, 0] == g].sum(-1) / 32 for g in range(8)])
    group = np.stack((clean, selected), axis=1)
    total = group.sum(0)
    means = np.concatenate((total[None] / 8, (total - group) / 7))

    # Only the 141 external readers from the original bank are eligible.
    # Compare each new grid separately, maximizing after scoring the subset.
    best = means[..., _DIRECT].max(-1, keepdims=True)
    extra = means[..., 152:].reshape(9, 2, 2, 3, 81).max(-1)
    controls = np.concatenate((means[..., _TARGETS], best, extra), axis=-1)
    delta = means[..., 150, None] - controls
    minimum = np.full(9, 0.01)
    minimum[0] = 0.03
    accepted = (
        (delta[0] >= minimum - _EPS) & (delta[1:] > _EPS).all(0) & passed[None, :, None]
    )
    return {
        "group": group,
        "mean": means[0],
        "delta": delta,
        "accepted": accepted,
        "both": np.asarray(accepted.all()),
    }
