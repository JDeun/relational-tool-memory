"""Causal transition probability after the two current diagnostic receipts."""

from operator import index

import numpy as np
from rtm_repair_memodayflow_bayes import _evidence


def gates(panel, length, switch=1 / 32, low=0.1, high=0.9):
    """Return P(state changed | prior deliveries, probes through this order).

    Each stream starts with equal state mass and no transition. The final stream
    may be truncated. The defaults use only the training environment's law.
    """
    if isinstance(length, (bool, np.bool_)) or index(length) < 1:
        raise ValueError("Expected a positive stream length")
    length = index(length)
    params = np.asarray([switch, low, high], dtype=np.float64)
    if params.shape != (3,) or not ((params >= 0) & (params <= 1)).all():
        raise ValueError("Invalid transition or retention probability")
    switch, rates = params[0], params[1:, None]
    n = len(panel["a"])

    def codes(key, shape, lo, hi):
        data = np.asarray(panel[key])
        if (
            data.shape != (n, *shape)
            or data.dtype.kind not in "iu"
            or (data < lo).any()
            or (data > hi).any()
        ):
            raise ValueError(f"Unexpected {key} values")
        return data.astype(np.int64, copy=False)

    a = codes("a", (4, 8), 0, 3)
    h = codes("h", (8,), 0, 3)
    item = codes("item", (), 4, 7)
    probes = codes("probes", (2,), 0, 3)
    receipts = codes("receipts", (2,), 0, 3)
    previous = codes("previous", (), -1, 3)
    if (probes[:, 0] == probes[:, 1]).any():
        raise ValueError("Expected distinct diagnostic products")
    if not np.array_equal(previous == -1, np.arange(n) % length == 0):
        raise ValueError("Each stream must start without delayed feedback")

    joint = np.empty((n, 2, 4), dtype=np.float64)
    for start in range(0, n, 1024):
        rows = slice(start, start + 1024)
        joint[rows] = _evidence(
            a[rows], h[rows], item[rows], probes[rows], receipts[rows], rates
        )
    observed = joint.sum(axis=2)
    starts = np.arange(0, n, length)
    if (observed[starts].sum(axis=1) <= 0).any():
        raise ValueError("Impossible opening receipts")
    prior = np.full((len(starts), 2), 0.5)
    gate = np.zeros(n, dtype=np.float64)
    for t in range(1, min(n, length)):
        rows = starts[starts + t < n] + t
        # Revisit the preceding joint likelihood with its now observed outcome.
        # The prior carried forward excludes that order's probes to count them once.
        past = prior[: len(rows)] * joint[rows - 1, :, previous[rows]]
        total = past.sum(axis=1, keepdims=True)
        if (total <= 0).any():
            raise ValueError("Impossible delayed feedback")
        past /= total
        change = switch * past[:, ::-1]
        prior = (1 - switch) * past + change
        marginal = (prior * observed[rows]).sum(axis=1)
        if (marginal <= 0).any():
            raise ValueError("Impossible diagnostic receipts")
        gate[rows] = (change * observed[rows]).sum(axis=1) / marginal
    return gate
