"""Replay four audit policies independently for every frozen training run."""

import numpy as np
from rtm_repair_memoquotaaudit_lookup import _codes, _lookup


def _check_actions(a, shape):
    if (
        a.shape != shape
        or a.dtype.kind not in "iu"
        or not np.isin(a[..., 0], (0, 1)).all()
        or not np.isin(a[..., 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected lane and amount actions for every request")


def verify_actions(d, y, public, delayed, now, actions, off):
    """Validate public aliases, flipped histories and transport-specific choices."""
    if (
        public.ndim != 4
        or not public.size
        or public.shape[2:] != (8, 6)
        or public.dtype.kind not in "iu"
    ):
        raise ValueError("Expected eight public requests with six binary columns")
    grid = public.shape[:2]
    for a in (delayed, now):
        if (
            a.shape != (*grid, 2, 6)
            or a.dtype.kind != "i"
            or not np.isin(a, (-1, 0, 1)).all()
        ):
            raise ValueError("Invalid audit choices")
    pred = y["pred"]
    if pred.shape != (3, 2, 2, 64, 10, 2) or pred.dtype.kind not in "iu":
        raise ValueError("Invalid frozen panel")
    _check_actions(actions, (3, 2, 2, *grid, 8, 4, 2))
    _check_actions(off, (2, *grid, 8, 2))
    key = _codes(public)
    policies = np.stack(
        (delayed[..., 5], now[..., 5], now[..., 2], now[..., 4]), axis=-1
    )
    direction = np.take_along_axis(policies, public[..., :1], axis=2)

    # The disabled input contains only the schema and preferred lane.
    south = d["site"] == "south"
    context = 2 * (d["transport"][south] == "mcp") + (d["preferred"][south] == "slate")
    disabled = np.empty((2, 4, 2), dtype=pred.dtype)
    disabled[:, context] = pred[0, 0, :, :, 1]
    np.testing.assert_array_equal(off, disabled[:, key >> 4])
    for seed, order in np.ndindex(3, 2):
        row = pred[seed, order]
        np.testing.assert_array_equal(row[:, :, 1], disabled[:, context])
        lookup = _lookup(d, {"pred": row, "direct": y["direct"]})
        expected = lookup[key[..., None], direction + 1, :2]
        np.testing.assert_array_equal(
            actions[seed, order], np.moveaxis(expected, -2, 0)
        )
    return True
