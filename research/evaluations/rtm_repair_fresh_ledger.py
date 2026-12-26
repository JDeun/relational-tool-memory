"""Rebuild per-tool direction beliefs from the purchased reports in a ledger."""

import numpy as np


def replay(tool, forecast, seen, draw):
    """Return all three pre-request grid indices and the final three indices.

    Only the requested tool advances its clock. Rounding uses the saved draw
    even if a revised earlier report changes the probability being rounded.
    """
    tool, forecast, seen, draw = map(np.asarray, (tool, forecast, seen, draw))
    if tool.ndim != 1 or any(x.shape != tool.shape for x in (forecast, seen, draw)):
        raise ValueError("Expected four equal-length vectors")
    if tool.size and (
        tool.dtype.kind not in "iu" or not np.isin(tool, (0, 1, 2)).all()
    ):
        raise ValueError("Tool indices must be integers from zero through two")
    if any(
        x.dtype.kind not in "iuf" or not np.isfinite(x).all()
        for x in (forecast, seen, draw)
    ):
        raise ValueError("Ledger entries must be finite real numbers")
    if not ((forecast >= 0) & (forecast <= 1)).all():
        raise ValueError("Forecasts must lie in [0, 1]")
    if not np.isin(seen, (-1, 0, 1)).all():
        raise ValueError("Reports must be -1, 0 or 1")
    if not ((draw >= 0) & (draw < 1)).all():
        raise ValueError("Rounding draws must lie in [0, 1)")

    before = np.empty((len(tool), 3), dtype=np.int64)
    state = np.full(3, 64, dtype=np.int64)
    for t, slot in enumerate(tool):
        before[t] = state
        w = state[slot] / 128.0
        if seen[t] != -1:
            positive = 0.1 + 0.8 * float(forecast[t])
            normal, reversed_ = positive, 1.0 - positive
            if seen[t] == 0:
                normal, reversed_ = reversed_, normal
            yes = w * normal
            no = (1.0 - w) * reversed_
            w = yes / (yes + no)
        position = 128 * (0.02 + 0.96 * w)
        lower = int(np.floor(position))
        state[slot] = lower + int(position - lower > draw[t])
    return before, state
