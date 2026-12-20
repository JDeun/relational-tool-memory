"""Hindsight limits on selecting among frozen, calibrated semantic readouts."""

import numpy as np

ON, OFF, SWAP = range(3)
SETS = ((OFF,), (OFF, ON), (OFF, ON, SWAP))
CAP = 12


def limits(p, y, mask):
    """Compare fixed direct checks and hindsight checks against like baselines.

    Rows are fixed and optimized checks. Columns follow SETS. The choice and
    prob arrays have only set and request axes because a check never changes
    which semantic probability is closest to the known target.
    """
    p, y, mask = map(np.asarray, (p, y, mask))
    if (
        p.shape != (3, 48)
        or p.dtype.kind not in "fiu"
        or not ((p >= 0) & (p <= 1)).all()
        or y.shape != (48,)
        or y.dtype.kind not in "biuf"
        or not np.isin(y, (0, 1)).all()
        or mask.shape != (48,)
        or mask.dtype != bool
        or mask.sum() > CAP
    ):
        raise ValueError(
            "Expected three probability rows, binary truth and up to 12 checks"
        )

    # Both risks increase with semantic squared error. Ties keep OFF first,
    # then ON, then SWAP. Binary targets also rule out a better convex mix.
    p = p.astype(np.float64, copy=False)
    error = (p - y) ** 2
    choice = np.stack(
        [np.take(ids, np.argmin(error[list(ids)], axis=0)) for ids in SETS]
    )
    prob = np.take_along_axis(p, choice, axis=0)
    best = np.take_along_axis(error, choice, axis=0)
    pre = 0.1875 + 0.25 * best
    checked = best + 0.04

    # Check only strictly helpful requests. Break equal savings by request index.
    saving = pre - checked
    order = np.argsort(-saving, axis=1, kind="stable")[:, :CAP]
    optimal = np.zeros_like(saving, dtype=bool)
    np.put_along_axis(optimal, order, True, axis=1)
    optimal &= saving > 0
    masks = np.stack([np.broadcast_to(mask, optimal.shape), optimal])
    item = np.where(masks, checked, pre)
    cost = item.mean(axis=-1)
    return {
        "cost": cost,
        "gain": cost[:, :1] - cost,
        "choice": choice,
        "prob": prob,
        "mask": masks,
        "item": item,
        "tool": item.reshape(2, 3, 12, 4).mean(axis=-1),
    }
