"""R7215. Independent group counts for arbitrary banks and state-dependent modes."""

import numpy as np
from rtm_repair_stopaudit_counts import _average

_PATH = (17, 4, 2, 2, 2, 16)


def _path(values, n):
    x = np.asarray(values)
    if x.shape != _PATH or x.dtype.kind not in "iu" or not np.isin(x, range(n)).all():
        raise ValueError(f"Expected inspection paths with codes 0 through {n - 1}")
    return x.astype(np.int64, copy=False)


def _mass(values):
    x = np.asarray(values)
    if (
        x.shape != (5, 5, 17)
        or x.dtype.kind != "f"
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (abs(x.sum(-1, dtype=float) - 1) > 1e-12).any()
    ):
        raise ValueError("Invalid trusted calibration distribution")
    return x.astype(float, copy=False)


def usage(mode, mass):
    """Return the three mode probabilities averaged over all 16 slots."""
    counts = np.eye(3, dtype=np.int8)[_path(mode, 3)].sum(axis=-2)
    return _average(counts, _mass(mass), 16)


def rates(index, merged, state, mass, mode=None):
    """Return each group's own means by prior, error persistence, model and reader."""
    index, merged = np.asarray(index), np.asarray(merged)
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid group, language or side")
    group, lang, side = index.astype(np.int64).T
    slot = 2 * group + lang
    if (np.bincount(slot, minlength=16) != 8).any():
        raise ValueError("Need eight tickets per operation and language")
    prefix = (2, 4) if mode is None else (2, 4, 3)
    if (
        merged.shape[:-2] != prefix
        or merged.shape[-1] != 128
        or merged.dtype.kind not in "iuf"
        or not np.isin(merged, (-1, 0, 1)).all()
    ):
        raise ValueError("Expected ternary votes for the indicated bank layout")

    # Treat the state and mode as a single event. Multiplying their separate
    # probabilities would incorrectly discard dependence on the same replies.
    code = _path(state, 4)
    if mode is not None:
        code = 3 * code + _path(mode, 3)
    categories = 4 if mode is None else 12
    events = np.eye(categories, dtype=np.int8)[code]
    weights = _average(events, _mass(mass), 1)

    # All eight tickets in a slot see the same correction. Pool integer
    # half-points by slot and sum the two languages for each operation pair.
    bank = merged.reshape(2, categories, merged.shape[-2], 128)
    points = 1 + bank.astype(np.int64) * (1 - 2 * side)
    rows = np.argsort(slot).reshape(16, 8)
    totals = points[..., rows].sum(-1)
    weighted = np.einsum("icsf,mfrs->sicmr", weights, totals)
    return (weighted[::2] + weighted[1::2]) / 32
