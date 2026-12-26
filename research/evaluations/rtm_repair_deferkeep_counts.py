"""R7149. Independent integer counts for retaining a one-call correction."""

import numpy as np

# Correct, reversed and withheld records for ++, --, -+, +-, 0+, +0, 0-, -0, 00.
_RECORDS = np.array(
    [
        [2, 0, 0],
        [0, 2, 0],
        [1, 1, 0],
        [1, 1, 0],
        [1, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [0, 1, 1],
        [0, 0, 2],
    ],
    dtype=np.int64,
)
_DISTRIBUTIONS = np.array(
    [
        [70, 10, 10, 10],
        [100, 0, 0, 0],
        [80, 0, 10, 10],
        [50, 30, 10, 10],
        [0, 0, 50, 50],
    ]
)
_ERROR_RATES = np.array([0, 10, 20, 30, 50])


def _contrast(counts):
    """Reselect each strongest comparison after any group has been omitted."""
    controls = np.stack(
        [
            counts[..., 11, 23],
            counts[..., 10, 23],
            counts[..., :11, 23].max(-1),
            counts[..., 0].max(-1),
            counts[..., 24].max(-1),
            counts[..., 1:23].max((-2, -1)),
        ],
        axis=-1,
    )
    return counts[..., 12, 23, None] - controls


def totals(decision, state, index, mix, noise, passed):
    """Average the two checked variants and apply the fixed R7138 distributions."""
    if (
        decision.shape != (2, 4, 2, 2, 14, 25, 128)
        or decision.dtype.kind not in "iu"
        or not np.isin(decision, (-1, 0, 1)).all()
        or state.shape != (4, 2, 2, 14, 16)
        or state.dtype.kind not in "iu"
        or not np.isin(state, np.arange(9)).all()
    ):
        raise ValueError("Invalid follow-up choices or states")
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], np.arange(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid assignment or restoration flags")
    group, language, side = index.astype(np.int64).T
    if not (np.bincount(2 * group + language, minlength=16) == 8).all():
        raise ValueError("Expected eight tickets for each group and language")
    if (
        mix.dtype.kind not in "iu"
        or noise.dtype.kind not in "iu"
        or not np.array_equal(mix, _DISTRIBUTIONS)
        or not np.array_equal(noise, _ERROR_RATES)
    ):
        raise ValueError("Unregistered mixture or inspection noise")

    # Marginalize the two uniformly selected inputs in half-point units.
    points = 2 + decision.sum(2, dtype=np.int64) * (1 - 2 * side)
    by_group = np.einsum("...t,gt->g...", points, group == np.arange(8)[:, None])
    world = by_group.sum(0)
    replies = np.column_stack((100 - noise, noise)).astype(np.int64)
    mass = mix.astype(np.int64)[:, None, :, None] * replies[None, :, None, :]
    weighted = np.einsum("ijwr,gmwrpk->gijmpk", mass, by_group)
    full = weighted.sum(0)
    delta = _contrast(full)
    leave = _contrast(full - weighted)

    records = _RECORDS[state].sum((1, 4))
    quality = np.einsum("ijwr,wrpc->ijpc", mass, records)
    safe = (quality[0, 2, 12, 1:] <= quality[0, 2, 0, 1:]).all()
    unit = 4 * 100 * 100
    accepted = (
        (100 * delta[0, 2] >= 128 * unit)
        & (leave[:, 0, 2] > 0).all(0)
        & passed[:, None]
        & safe
    )
    return {
        "world": world / (4 * 128),
        "mean": full / (unit * 128),
        "quality": quality / (100 * 100 * 2 * 16 * 2),
        "delta": delta / (unit * 128),
        "leave": leave / (unit * 112),
        "accepted": accepted,
        "both": accepted.all(0),
    }
