"""Count layer-43 MLP projections for an early read and its continuation."""

import numpy as np


def analyze(ids, loc, first, second, reuse):
    """Count work for a single batch in original row order, without timing it.

    first and second select the rows that remain after 42 and 43. Only
    endpoints flagged by reuse are omitted from the continuation projection.
    """
    if (
        type(ids) is not np.ndarray
        or ids.dtype != np.int64
        or ids.ndim != 2
        or len(ids) != 8
        or not ids.shape[1]
        or type(loc) is not np.ndarray
        or loc.dtype != np.int64
        or loc.shape != (8, 3)
    ):
        raise ValueError("Expected int64 tokens [8,T] and locations [8,3]")
    last = loc[:, 0]
    if (
        (last < 0).any()
        or (last >= ids.shape[1]).any()
        or (ids < 0).any()
        or ids[np.arange(ids.shape[1]) > last[:, None]].any()
    ):
        raise ValueError("Invalid token, endpoint or right padding")
    if (
        any(
            type(m) is not np.ndarray or m.dtype != np.bool_ or m.shape != (8,)
            for m in (first, second, reuse)
        )
        or (second & ~first).any()
        or (reuse & ~second).any()
    ):
        raise ValueError("Expected nested boolean row masks")

    # Once a pair differs, later matching tokens cannot share a projection.
    # Each endpoint is private even if the complete token strings agree.
    common = np.logical_and.accumulate(ids[::2] == ids[1::2], axis=1).sum(axis=1)
    shared = np.minimum(common, np.minimum(last[::2], last[1::2]))
    lengths = last + 1

    def unique(keep):
        both = keep[::2] & keep[1::2]
        return int(lengths[keep].sum() - shared[both].sum())

    before, after = unique(first), unique(second)
    p, k, r = (int(mask.sum()) for mask in (first, second, reuse))
    return {
        "before": before,
        "after": after,
        "projections": p + after - r,
        "remaining": k,
        "rowsBefore": p,
        "reused": r,
        "dropped": p - k,
        "launches": int(p > 0) + int(after > r),
    }
