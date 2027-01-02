"""R7185. Independent counts for the expanded late-fusion reader bank."""

import numpy as np
from rtm_repair_causeuse_counts import _EPS, _UNIT, _frequencies, _validate

_DIRECT = [*range(1, 23), *range(25, 44)]


def _gaps(pooled):
    """Compare after pooling the five persistence levels and retained requests."""
    direct = pooled[..., _DIRECT]
    alternatives = np.stack(
        (
            pooled[..., 6, 24],
            pooled[..., 6, 23],
            direct[..., 6, :].max(-1),
            direct.max((-2, -1)),
            pooled[..., 23:25].max((-2, -1)),
        ),
        axis=-1,
    )
    return pooled[..., 6, 0, None] - alternatives


def totals(bank, state, mass, index, passed):
    """Marginalize the calibration count independently of the scored tickets."""
    # Keep the R7164 checks on the original 25 readers and calibration law.
    if bank.shape != (2, 4, 44, 128) or not np.isin(bank[:, :, 25:], (-1, 0, 1)).all():
        raise ValueError("Expected 44 ternary readers")
    slot, side = _validate(bank[:, :, :25], state, mass, index, passed)
    weights = _frequencies(state, mass)
    # Each request receives two points per hit or one per tie. Sum first
    # within the slot sharing one final state, then across both languages.
    points = 1 + bank.astype(np.int64) * (1 - 2 * side)
    slots = np.argsort(slot).reshape(16, 8)
    by_slot = points[..., slots].sum(-1)
    weighted = np.einsum("icpsf,mfrs->sicmpr", weights, by_slot)
    groups = weighted.reshape(8, 2, 5, 5, 2, 7, 44).sum(1)
    score = groups.sum(0)
    pooled = score.sum(1)
    scale = 2 * _UNIT * 5
    delta = _gaps(pooled) / (128 * scale)
    leave = _gaps(pooled - groups.sum(2)) / (112 * scale)
    accepted = (delta[0] >= 0.01 - _EPS) & (leave[:, 0] > _EPS).all(0) & passed[:, None]
    return {
        "mean": score / (128 * 2 * _UNIT),
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
    }
