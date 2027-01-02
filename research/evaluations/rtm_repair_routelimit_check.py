"""R7245. Verify both feasible mixtures without replaying the search."""

import numpy as np
from rtm_repair_gainpair_counts import _mass, _path


def _mixture(x, shape, total):
    x = np.asarray(x)
    if (
        x.shape != shape
        or x.dtype.kind not in "iu"
        or (x < 0).any()
        or (x > total).any()
        or (x.sum(-1, dtype=np.int64) != total).any()
    ):
        raise ValueError(f"Expected nonnegative integer counts summing to {total}")
    return x.astype(np.int64, copy=False)


def _weights(index, state, mass):
    """Integrate the calibration and error law in units of half a ticket."""
    # Each joint error probability is affine in j=4c. For each K, its
    # zeroth and first moments retain the dependence of K on persistence.
    law = _mass(mass)[0] / 5
    a = law.sum(0)
    b = np.arange(5) @ law
    counts = np.stack((16 * a + b, 4 * a - b, 4 * a - b, a + b), axis=1).reshape(
        17, 2, 2
    )
    paths = _path(state, 4)
    slots = 2 * index[:, 0].astype(int) + index[:, 1].astype(int)
    if (np.bincount(slots, minlength=16) != 8).any():
        raise ValueError("Unbalanced operation and language assignments")
    probability = np.stack(
        [
            np.einsum("kbt,w,kwvbts->s", counts, [7, 1, 1, 1], paths == f)
            for f in range(4)
        ]
    ) / (25 * 10 * 2)
    return probability[:, slots] / (128 * 2)


def audit(index, bank, grid, state, mass, actions, opponents):
    """Recompute the lower and upper bounds and two absolute accuracy ceilings."""
    index, bank, grid = map(np.asarray, (index, bank, grid))
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid request index")
    for source, n in ((bank, 68), (grid, 81)):
        if (
            source.shape != (2, 4, n, 128)
            or source.dtype.kind not in "ifu"
            or not np.isin(source, (-1, 0, 1)).all()
        ):
            raise ValueError("Invalid decision bank")
    if not np.array_equal(bank[:, :, 13], grid[:, :, 0]):
        raise ValueError("Bypass mismatch")
    actions = _mixture(actions, (2, 4, 128, 3), 1024)
    opponents = _mixture(opponents, (2, 82), 1025)
    weights = _weights(index, state, mass)
    truth = 1 - 2 * index[:, 2].astype(np.int64)
    points = 1 + np.concatenate((bank, grid), axis=2).astype(np.int64) * truth
    direct = np.delete(points, [0, 23, 24, 44, 45, 46, 47, 48], axis=2)
    best = np.einsum("mfrt,ft->mr", direct, weights).max(-1)
    internal = points[:, :, [13, 45, 46]].transpose(0, 1, 3, 2)
    oracle = np.einsum("mft,ft->m", internal.max(-1), weights)

    # A direct response under bypass uses (0,0). Under relation only,
    # it keeps the first gain and sets the second to zero.
    gains = points[:, :, 68:].transpose(0, 1, 3, 2).reshape(2, 4, 128, 9, 9)
    use = actions[..., None, None]
    external = (
        gains[..., :1, :1] * use[..., 0, :, :]
        + gains[..., :, :1] * use[..., 1, :, :]
        + gains * use[..., 2, :, :]
    )
    policy = np.einsum("mft,ft->m", (internal * actions).sum(-1), weights) / 1024
    strongest = np.einsum("mftgh,ft->mgh", external, weights).max((1, 2)) / 1024
    lower = policy - np.maximum(best, strongest)

    # For the opponent certificate, optimize independently within each
    # state and ticket. Subtract the action-independent fixed term once.
    mix = opponents[:, 1:].reshape(2, 9, 9)
    response = np.stack(
        (
            gains[..., 0, 0] * mix.sum((1, 2))[:, None, None],
            np.einsum("mftg,mg->mft", gains[..., 0], mix.sum(-1)),
            np.einsum("mftgh,mgh->mft", gains, mix),
        ),
        axis=-1,
    )
    peak = (1025 * internal - response).max(-1)
    upper = (np.einsum("mft,ft->m", peak, weights) - best * opponents[:, 0]) / 1025
    if (lower > upper + 1e-12).any():
        raise ValueError("Inconsistent certificate bounds")
    return {"lower": lower, "upper": upper, "oracle": oracle, "static": best}
