"""R7164. Independent state counts and held-out policy comparisons."""

import numpy as np

_PRIORS = np.array(
    [[7, 1, 1, 1], [10, 0, 0, 0], [8, 0, 1, 1], [5, 3, 1, 1], [0, 0, 5, 5]],
    dtype=np.int64,
)
# Joint error probabilities in 25ths. Moving from independence to a
# complete copy transfers four units from each off-diagonal to the diagonal.
_ERRORS = np.array(
    [[[16 + j, 4 - j], [4 - j, 1 + j]] for j in range(5)], dtype=np.int64
)
_UNIT = 10 * 2 * 25
_EPS = 1e-12


def _validate(bank, state, mass, index, passed):
    for data, shape, allowed in (
        (bank, (2, 4, 25, 128), (-1, 0, 1)),
        (state, (17, 4, 2, 2, 2, 7, 16), range(4)),
    ):
        if (
            data.shape != shape
            or data.dtype.kind not in "iu"
            or not np.isin(data, allowed).all()
        ):
            raise ValueError("Invalid response bank or record states")
    if (state[..., :5, :] != state[:1, ..., :5, :]).any():
        raise ValueError("A fixed policy depends on the calibration count")
    if (
        mass.shape != (2, 5, 5, 17)
        or mass.dtype.kind != "f"
        or not np.isfinite(mass).all()
        or (mass < 0).any()
        or (abs(mass.sum(-1, dtype=float) - 1) > _EPS).any()
    ):
        raise ValueError("Invalid calibration probabilities")
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid request assignments or restoration flags")
    group, lang, side = index.astype(np.int64).T
    slot = 2 * group + lang
    if not (np.bincount(slot, minlength=16) == 8).all():
        raise ValueError("Need eight tickets in every group-language slot")
    return slot, side


def _frequencies(state, mass):
    # Count each of the four possible final states before reading any ticket.
    # The inspected input is uniform. Preserve K through the world/error sum
    # so that its distribution is independent of the target observations.
    counts = np.eye(4, dtype=np.int64)[state].sum(axis=2)
    joint = _PRIORS[:, None, :, None, None] * _ERRORS[None, :, None, :, :]
    by_k = np.tensordot(joint, counts, axes=((2, 3, 4), (1, 2, 3)))
    if not (by_k.sum(-1) == _UNIT).all():
        raise ValueError("Lost state probability")
    frequencies = by_k[:, :, 0].astype(float)
    for monitor, policy in enumerate((5, 6)):
        frequencies[:, :, policy] = np.einsum(
            "ick,icksf->icsf", mass[monitor].astype(float), by_k[:, :, :, policy]
        )
    return frequencies


def _contrast(averaged):
    """Choose controls only after averaging persistence, for each retained subset."""
    candidate = averaged[..., 6, 23]
    comparisons = np.stack(
        [
            averaged[..., 1, 23],
            averaged[..., :5, 23].max(-1),
            averaged[..., 5, 23],
            averaged[..., 0].max(-1),
            averaged[..., 24].max(-1),
            averaged[..., 1:23].max((-2, -1)),
        ],
        axis=-1,
    )
    return candidate[..., None] - comparisons


def totals(bank, state, mass, index, passed):
    """Return accuracy, wrong-label fractions, full and omitted-group gaps, and gates."""
    slot, side = _validate(bank, state, mass, index, passed)
    frequencies = _frequencies(state, mass)
    # Two points per hit, one per tie. Each state applies to all eight
    # requests in the matching group and language.
    points = 1 + bank.astype(np.int64) * (1 - 2 * side)
    by_slot = np.einsum("mfrt,st->mfrs", points, np.arange(16)[:, None] == slot)
    weighted = np.einsum("icpsf,mfrs->sicmpr", frequencies, by_slot)
    groups = weighted[::2] + weighted[1::2]
    total = groups.sum(0)
    mean = total / (_UNIT * 2 * 128)
    wrong = (frequencies @ np.array([0, 2, 1, 1])).sum(-1) / (_UNIT * 2 * 16)

    pooled = total.mean(axis=1)
    delta = _contrast(pooled) / (_UNIT * 2 * 128)
    leave = _contrast(pooled[None] - groups.mean(axis=2)) / (_UNIT * 2 * 112)
    primary = wrong[0].mean(axis=0)
    safe = (primary[1] - primary[6] >= 0.01 - _EPS) and primary[6] <= primary[
        :5
    ].min() + _EPS
    accepted = (
        (delta[0] >= 0.01 - _EPS)
        & (leave[:, 0] > _EPS).all(axis=0)
        & passed[:, None]
        & safe
    )
    return {
        "mean": mean,
        "wrong": wrong,
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
    }
