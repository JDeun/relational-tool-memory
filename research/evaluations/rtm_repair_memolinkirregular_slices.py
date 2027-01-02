"""Summarize frozen risks in the latter half of each actual phase."""

import numpy as np


def late(risk, direction, bounds):
    """Pool retained cases by direction and phase, with zero for empty groups."""
    if risk.shape != (8192, 5) or risk.dtype.kind != "f" or not np.isfinite(risk).all():
        raise ValueError("risk")
    if (
        direction.shape != (32,)
        or direction.dtype.kind not in "iu"
        or not np.isin(direction, (0, 1)).all()
    ):
        raise ValueError("direction")
    if (
        bounds.shape != (32, 3)
        or bounds.dtype.kind not in "iu"
        or (bounds <= 0).any()
        or (bounds >= 256).any()
        or (bounds[:, 1:] <= bounds[:, :-1]).any()
    ):
        raise ValueError("bounds")

    total = np.zeros((2, 4, 5), np.float64)
    count = np.zeros((2, 4), np.int64)
    for series, group, cuts in zip(
        risk.reshape(32, 256, 5), direction, bounds, strict=True
    ):
        start = 0
        for phase, end in enumerate((*cuts.tolist(), 256)):
            mid = start + (end - start) // 2
            total[group, phase] += series[mid:end].sum(axis=0, dtype=np.float64)
            count[group, phase] += end - mid
            start = end
    mean = np.divide(
        total, count[..., None], out=np.zeros_like(total), where=count[..., None] > 0
    )
    return {"lateMean": mean, "lateN": count}
