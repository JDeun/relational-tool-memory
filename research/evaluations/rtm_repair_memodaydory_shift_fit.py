"""Fit only input-zero to input-one transitions on the earlier training cohort."""

import numpy as np
from rtm_repair_memodaydory_recap_fit import balanced
from rtm_repair_memodaydory_shift_signal import SITES, features, separate
from rtm_repair_memodaydory_site_fit import _unit


def ridge(f, y):
    return f.T @ np.linalg.solve(f @ f.T + np.eye(len(f)), y)


def fit(h, y):
    if (
        h.ndim != 4
        or h.shape[:3] != (len(SITES), len(y), 16)
        or y.shape != (len(y), 16)
        or y.dtype != np.bool_
        or h.dtype != np.float32
        or not len(y)
        or not np.isfinite(h).all()
    ):
        raise ValueError("Expected matched training tools in prior/current order")
    w = h.shape[-1]
    read = np.stack(
        [balanced(_unit(x.reshape(-1, w).astype(float)), y.ravel()) for x in h]
    )
    batch = h[SITES.index(25)]
    sign = np.where(y, 1.0, -1.0)
    f = features(
        batch[:, :8].reshape(-1, w), batch[:, 8:].reshape(-1, w), sign[:, :8].ravel()
    )
    truth = sign[:, 8:].ravel()
    mean, diff = separate(f)
    m, d = separate(truth)
    # The two orientations of one setting contrast share a single target magnitude.
    return {
        "read": read,
        "g": ridge(f, truth),
        "ma": ridge(mean, np.column_stack((m, abs(d)))),
        "d": ridge(np.concatenate((diff, -diff)), np.r_[d, -d]),
    }
