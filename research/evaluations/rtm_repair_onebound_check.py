"""R7251. Independent action-wise ceiling against one fixed gain pair."""

import numpy as np
from rtm_repair_routelimit_check import _weights

_GAINS = (0, 0.5, 1, 2, 4, 8, 16, 32, 64)


def audit(index, bank, grid, state, mass):
    """Compare each internal action with the corresponding direct response."""
    index, bank, grid = map(np.asarray, (index, bank, grid))
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid operation, language or side")
    for votes, width in ((bank, 68), (grid, 81)):
        if (
            votes.shape != (2, 4, width, 128)
            or votes.dtype.kind not in "iuf"
            or not np.isin(votes, (-1, 0, 1)).all()
        ):
            raise ValueError("Invalid reader decisions")
    if not np.array_equal(bank[:, :, 13], grid[:, :, 0]):
        raise ValueError("Bypass mismatch")

    weights = _weights(index, state, mass)
    internal = bank[:, :, [13, 45, 46]].astype(np.int8)
    direct = np.empty_like(internal)
    for model, gain in enumerate((1, 2)):
        row = _GAINS.index(gain)
        direct[model] = grid[model][:, [0, 9 * row, 9 * row + row]]

    # The constant half-point for a tie cancels in a paired difference.
    # Maximize within each ticket and state, before averaging either axis.
    signed = (internal - direct) * (1 - 2 * index[:, 2].astype(np.int64))
    best = signed.max(2)
    return {
        "upper": np.einsum("mft,ft->m", best, weights),
        "clean": best[:, 0].sum(-1) / 256,
        "mismatch": np.count_nonzero(internal != direct, axis=(1, 2, 3)),
        "favorable": np.count_nonzero(best > 0, axis=(1, 2)),
    }
