"""R7191 and R7194. Independent clean and transfer counts for late readers."""

import numpy as np
from rtm_repair_causeuse_counts import _EPS, _UNIT, _frequencies

_DIRECT = [*range(1, 23), *range(25, 44), *range(49, 68)]
_PREVIOUS = [0, 1, *range(9, 50)]


def _points(votes, shape, index):
    if (
        votes.shape != shape
        or votes.dtype.kind not in "iuf"
        or not np.isin(votes, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid reader decisions")
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid operation, language or side")
    group, lang, side = index.astype(np.int64).T
    slot = 2 * group + lang
    if not (np.bincount(slot, minlength=16) == 8).all():
        raise ValueError("Expected eight tickets per operation and language")
    # Integer half-points, summed within each shared history slot.
    points = 1 + votes.astype(np.int64) * (1 - 2 * side)
    return points[..., np.argsort(slot).reshape(16, 8)].sum(-1)


def _report(mean, groups, unit, *, transfer):
    """Reselect controls after pooling requests for each of the nine subsets."""
    total = groups.sum(0, keepdims=True)
    pooled = np.concatenate((total, total - groups))
    if transfer:
        bank = pooled[..., 6, :]
        best = bank[..., _DIRECT].max(-1)
        extra = [pooled[..., _DIRECT].max((-2, -1))]
    else:
        bank = pooled[..., 50:]
        best = np.maximum(bank[..., _DIRECT].max(-1), pooled[..., _PREVIOUS].max(-1))
        extra = []
    result = {"mean": mean}
    for reader, comparisons in (
        (0, [bank[..., i] for i in (24, 44, 48, 23)] + [best]),
        (46, [bank[..., i] for i in (45, 47, 48, 23)] + [best, bank[..., 0]]),
    ):
        gaps = bank[..., reader, None] - np.stack(comparisons + extra, axis=-1)
        result[f"delta{reader}"] = gaps[0] / (128 * unit)
        result[f"leave{reader}"] = gaps[1:] / (112 * unit)
    return result


def clean(choice, index):
    """Evaluate the clean bank alongside the previous 50 choices."""
    slots = _points(choice, (2, 118, 128), index)
    groups = (slots[..., ::2] + slots[..., 1::2]).transpose(2, 0, 1)
    return _report(groups.sum(0) / 256, groups, 2, transfer=False)


def transfer(bank, state, mass, index):
    """Return all conditional means and primary-prior, persistence-averaged gaps."""
    slots = _points(bank, (2, 4, 68, 128), index)
    if (
        state.shape != (17, 4, 2, 2, 2, 7, 16)
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
        or (state[..., :5, :] != state[:1, ..., :5, :]).any()
    ):
        raise ValueError("Invalid final states or calibration-dependent fixed policy")
    if (
        mass.shape != (2, 5, 5, 17)
        or mass.dtype.kind != "f"
        or not np.isfinite(mass).all()
        or (mass < 0).any()
        or (abs(mass.sum(-1, dtype=float) - 1) > _EPS).any()
    ):
        raise ValueError("Invalid calibration probabilities")
    weights = _frequencies(state, mass)
    counts = np.einsum("icpsf,mfrs->sicmpr", weights, slots)
    mean = counts.sum(0) / (2 * _UNIT * 128)
    primary = counts[:, 0].sum(1)
    groups = primary[::2] + primary[1::2]
    return _report(mean, groups, 2 * _UNIT * 5, transfer=True)
