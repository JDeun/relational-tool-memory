"""R7152. Independent integer counts for a second, potentially correlated probe."""

import numpy as np

_MIX = np.array(
    [
        [70, 10, 10, 10],
        [100, 0, 0, 0],
        [80, 0, 10, 10],
        [50, 30, 10, 10],
        [0, 0, 50, 50],
    ],
    dtype=np.int64,
)
# Joint error counts out of 25, indexed by first and second error.
# At half persistence the table is the mean of IID and identical errors.
_ERROR = np.array(
    [[[16, 4], [4, 1]], [[18, 2], [2, 3]], [[20, 0], [0, 5]]], dtype=np.int64
)
# Columns correspond to no second call, repeated input and other input.
_CASES = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 1, 1], [0, 2, 2]])
_RECORDS = np.array([[2, 0, 0], [0, 2, 0], [1, 1, 0], [1, 1, 0]], dtype=np.int64)


def _contrast(counts):
    """Choose the strongest alternative separately in each retained subset."""
    controls = np.stack(
        [
            counts[..., 1, 23],
            counts[..., :8, 23].max(-1),
            counts[..., 0].max(-1),
            counts[..., 24].max(-1),
            counts[..., 1:23].max((-2, -1)),
        ],
        -1,
    )
    return counts[..., 8, 23, None] - controls


def _validate(decision, state, second, index, mix, passed):
    for array, shape, values in (
        (decision, (2, 4, 2, 2, 2, 9, 25, 128), (-1, 0, 1)),
        (state, (4, 2, 2, 2, 9, 16), range(4)),
        (second, (4, 2, 2, 9, 16), (-1, 0, 1)),
    ):
        if (
            array.shape != shape
            or array.dtype.kind not in "iu"
            or not np.isin(array, values).all()
        ):
            raise ValueError("Invalid second probe, state or decision")
    if (
        mix.dtype.kind not in "iu"
        or not np.array_equal(mix, _MIX)
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid mixtures or restoration flags")
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], np.arange(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid request assignment")
    group, language, side = index.astype(np.int64).T
    slot = 2 * group + language
    if not (np.bincount(slot, minlength=16) == 8).all():
        raise ValueError("Expected eight tickets per operation and language")
    skip = second == -1
    if (skip & (state[:, :, :, 0] != state[:, :, :, 1])).any() or (
        skip[..., slot][None, ..., None, :]
        & (decision[:, :, :, :, 0] != decision[:, :, :, :, 1])
    ).any():
        raise ValueError("An unused second response changed a prediction or record")
    return slot, side


def totals(decision, state, second, index, mix, passed):
    """Return rates, record quality, probe allocation and the five adoption checks."""
    slot, side = _validate(decision, state, second, index, mix, passed)
    # The route may depend on the first reply. Select one row of the
    # matching joint table per slot, rather than mixing entire route tables.
    first = np.arange(2)[None, None, :, None, None]
    rows = _ERROR[_CASES][:, second + 1, first]
    joint = np.moveaxis(rows, -1, 4)
    # Sum half-points within slots, retaining the operation for omissions.
    points = 1 + decision.astype(np.int8) * (1 - 2 * side).astype(np.int8)
    ordered = np.argsort(slot).reshape(16, 8)
    per_slot = points[..., ordered].sum(-1, dtype=np.int64)
    by_world = np.einsum("cwvabps,mwvabprs->cwmprs", joint, per_slot)
    groups = by_world.reshape(5, 4, 2, 9, 25, 8, 2).sum(-1)
    by_group = np.einsum("iw,cwmprg->gicmpr", _MIX, groups)
    full = by_group.sum(0)
    delta = _contrast(full)
    leave = _contrast(full - by_group)
    quality = np.einsum("iw,cwvabps,wvabpsf->icpf", _MIX, joint, _RECORDS[state])
    # Routing precedes the second response, so its marginal is invariant
    # to persistence. A skipped second call contributes zero.
    other = np.einsum("iw,a,wvaps->ip", _MIX, np.array([4, 1]), second == 1)
    other = np.repeat(other[:, None], 5, axis=1) / (100 * 2 * 5 * 16)

    mass = 100 * 2 * 25
    record_unit = mass * 16 * 2
    wrong = quality[0, 1, :, 1]
    safe = (100 * (wrong[1] - wrong[8]) >= record_unit) and wrong[8] <= wrong[2:7].min()
    accepted = (
        (100 * delta[0, 1] >= 2 * 128 * mass)
        & (leave[:, 0, 1] > 0).all(0)
        & passed[:, None]
        & safe
    )
    return {
        "mean": full / (2 * 128 * mass),
        "quality": quality / record_unit,
        "other": other,
        "delta": delta / (2 * 128 * mass),
        "leave": leave / (2 * 112 * mass),
        "accepted": accepted,
        "both": accepted.all(0),
    }
