"""R8374–76. Separate the value of a follow-up signal from the final write."""

import numpy as np
from rtm_repair_memostill_metrics import _binary, _contrast, _copies


def _rank(gap):
    gap = np.asarray(gap)
    if (
        gap.shape != (256, 6)
        or gap.dtype != np.float64
        or not np.isfinite(gap).all()
        or (gap < 0).any()
    ):
        raise ValueError("Expected six finite nonnegative float64 gaps per request")
    return np.argsort(gap, axis=0, kind="stable")


def selected(gap):
    """Flag 64 checks for each signal in soft, off, hard, hybrid, hidden, char order."""
    mask = np.zeros((256, 6), dtype=bool)
    mask[_rank(gap)[:64], np.arange(6)] = True
    return mask


def metrics(gap, one, two, group):
    """Reassign each fixed budget before selecting the strongest controls."""
    one = _binary(one, (256, 4))
    two = _binary(two, (256, 4))
    ranks = _rank(gap)
    copies = _copies(group, 837404)
    base = copies @ one
    gain = two.astype(np.int64) - one
    totals = np.empty((len(copies), 11), dtype=np.float64)
    # Uniformly allocating 64 of 256 checks includes each copy with chance 1/4.
    totals[:, 1] = base[:, 0] + 0.25 * (copies @ gain[:, 0])
    # Each signal drives the same hard write. Some additionally drive a
    # direct reader, specified by (reader index, output column).
    direct = {0: (1, 10), 3: (1, 7), 4: (2, 8), 5: (3, 9)}
    for signal, order in enumerate(ranks.T):
        # Count selected copies, preserving input order on tied gaps even
        # when the 64th check splits a set of identical resampled requests.
        prefix = copies[:, order].cumsum(axis=1)
        np.minimum(prefix, 64, out=prefix)
        allocated = np.diff(prefix, axis=1, prepend=0)
        col = (0, 2, 3, 4, 5, 6)[signal]
        totals[:, col] = base[:, 0] + allocated @ gain[order, 0]
        if signal in direct:
            reader, col = direct[signal]
            totals[:, col] = base[:, reader] + allocated @ gain[order, reader]

    rivals = np.column_stack(
        (totals[:, 1:7].max(axis=1), totals[:, 7:10].max(axis=1), totals[:, 10])
    )
    stats, passed = _contrast(totals, rivals)
    return {
        "counts": totals[0],
        **stats,
        "improved": passed[:2].all(),
        "internal": passed.all(),
    }
