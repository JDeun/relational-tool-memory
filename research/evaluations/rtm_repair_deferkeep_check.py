"""R7147. Replay the stored corrections on a separate batch of requests."""

import numpy as np
from rtm_repair_orientuse_check import _bank
from rtm_repair_reliant_audit import _read

_SIGNS = ((1, 1), (-1, -1), (-1, 1), (1, -1), (0, 1), (1, 0), (0, -1), (-1, 0), (0, 0))
_EPS = 1e-12


def _states(past):
    old = np.asarray(past["state"])
    q = _read(past, "q", (4, 16))
    posterior = _read(past, "posterior", (4, 2, 2, 16, 2))
    if (
        old.shape != (4, 2, 2, 11, 16)
        or old.dtype.kind not in "iu"
        or not np.isin(old, np.arange(9)).all()
        or (old[:, :, :, 0] != np.arange(4)[:, None, None, None]).any()
        or ((q < 0) | (q > 1)).any()
        or ((posterior < 0) | (posterior > 1)).any()
    ):
        raise ValueError("Invalid initial state or probabilities")
    state = np.empty((4, 2, 2, 14, 16), np.int8)
    state[:, :, :, :11] = old
    state[:, :, :, 11:] = old[:, :, :, :1]
    for w, v, b, k in np.ndindex(4, 2, 2, 16):
        if q[w, k] > 0.5 + _EPS:
            continue
        # R7138 stores posterior coordinates in the original variant order.
        p = posterior[w, v, b, k]
        hard = tuple(1 if x >= 0.5 - _EPS else -1 for x in p)
        selective = tuple(
            1 if x >= 0.75 - _EPS else -1 if x <= 0.25 + _EPS else 0 for x in p
        )
        a, c = _SIGNS[w]
        for policy, (left, right) in enumerate((hard, selective), 12):
            state[w, v, b, policy, k] = _SIGNS.index((a * left, c * right))
    return state


def reconstruct(past, fixed, index):
    """Return carried states and follow-up votes without reusing live replies."""
    index = np.asarray(index)
    if index.shape != (128, 3):
        raise ValueError("Expected 128 follow-up requests")
    route = index[:, :2]
    if (
        route.dtype.kind not in "iu"
        or not np.isin(route[:, 0], np.arange(8)).all()
        or not np.isin(route[:, 1], (0, 1)).all()
    ):
        raise ValueError("Invalid group or language")
    slot = 2 * route[:, 0].astype(int) + route[:, 1].astype(int)
    if not (np.bincount(slot, minlength=16) == 8).all():
        raise ValueError("Expected eight requests per group and language")

    state = _states(past)
    readers = _read(fixed, "readers", (6, 12, 128))
    for key in ("choice", "values"):
        _read(fixed, key, (2, 55, 128))
    bank = np.empty((2, 9, 25, 128), np.int8)
    bank[:, :, :23] = _bank(fixed, readers, True)
    for channel, key in enumerate(("residual", "late"), 23):
        signs = _read(fixed, key, (2, 8, 128))
        if not np.isin(signs, (-1, 0, 1)).all():
            raise ValueError(f"Invalid {key} signs")
        bank[:, :8, channel] = signs
        bank[:, 8, channel] = bank[:, 8, 13]

    decision = np.empty((2, 4, 2, 2, 14, 25, 128), np.int8)
    for t, k in enumerate(slot):
        decision[..., t] = bank[..., t][:, state[..., k], :]
    return state, decision
