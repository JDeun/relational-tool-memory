"""R7197. Count outcomes separately for each inspection path before integration."""

import numpy as np

_PATH = (17, 4, 2, 2, 2, 3, 16)
_PRIOR = np.array(
    [
        [7, 1, 1, 1],
        [10, 0, 0, 0],
        [8, 0, 1, 1],
        [5, 3, 1, 1],
        [0, 0, 5, 5],
    ],
    dtype=np.int64,
)


def _validate(calls, state, bank, mass, index):
    for x, shape, options in (
        (calls, _PATH, (0, 1, 2)),
        (state, _PATH, (0, 1, 2, 3)),
        (bank, (2, 4, 68, 128), (-1, 0, 1)),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or not np.isin(x, options).all()
        ):
            raise ValueError("Invalid inspection count, final state or vote")
    if (
        mass.shape != (5, 5, 17)
        or mass.dtype.kind != "f"
        or not np.isfinite(mass).all()
        or (mass < 0).any()
        or (abs(mass.sum(axis=2, dtype=float) - 1) > 1e-12).any()
    ):
        raise ValueError("Invalid trusted calibration distribution")
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid ticket index")
    group, language, side = index.astype(np.int64).T
    slot = 2 * group + language
    if (np.bincount(slot, minlength=16) != 8).any():
        raise ValueError("Need eight requests per group and language")
    return slot, side


def _average(values, mass, scale):
    # Each inspection is wrong with probability 1/5. At full persistence
    # only the diagonal survives. Both endpoints are in units of 1/25.
    counts = np.array([4, 1], dtype=np.int64)
    independent = np.outer(counts, counts)
    shared = 5 * np.diag(counts)
    j = np.arange(5)[:, None, None]
    joint = ((4 - j) * independent + j * shared) // 4
    # Sum both equally likely first-input choices with the two error flags.
    # Keep the trusted monitor count separate until its conditional law is used.
    by_count = np.einsum(
        "iw,jbt,kwvbt...->ijk...", _PRIOR, joint, values, dtype=np.int64
    )
    integrated = np.einsum("ijk,ijk...->ij...", mass, by_count, dtype=np.float64)
    return integrated / (10 * 2 * 25 * scale)


def totals(calls, state, bank, mass, index):
    """Return ticket accuracy, incorrect label rate and the 0/1/2-call distribution."""
    calls, state, bank, mass, index = map(np.asarray, (calls, state, bank, mass, index))
    slot, side = _validate(calls, state, bank, mass, index)
    # One tie earns one half-point, one hit two. Sum within each slot,
    # then select that slot's actual final state on each inspection path.
    points = 1 + bank.astype(np.int16) * (1 - 2 * side.astype(np.int16))
    rows = np.argsort(slot).reshape(16, 8)
    table = points[..., rows].sum(axis=-1, dtype=np.int16).transpose(1, 3, 0, 2)
    selected = table[state, np.arange(16)].sum(axis=-3).swapaxes(-3, -2)
    wrong = np.array([0, 2, 1, 1])[state].sum(axis=-1)
    usage = np.stack([(calls == n).sum(axis=-1) for n in range(3)], axis=-1)
    return {
        "mean": _average(selected, mass, 2 * 128),
        "wrong": _average(wrong, mass, 2 * 16),
        "usage": _average(usage, mass, 16),
    }
