"""Verify R6073–6078 costs and compare policies using 256 paired histories."""

import numpy as np


def _costs(state, choice):
    groups = state[:, :, 16:]
    ab = groups == 1
    ba = groups == 2
    failed = ab | ba
    first = np.argmax(failed, axis=-1, keepdims=True)
    # A shared conversion is rejected only by the opposite failure direction.
    # With no failures both counts vanish, but the shared check is still paid.
    first_ab = np.take_along_axis(ab, first, axis=-1)
    opposite = np.where(first_ab, ba, ab).sum(axis=-1)
    # Converting separately is rejected precisely when formats already agree.
    matched = (~failed).sum(axis=-1)
    rejects = np.where(choice, opposite, matched).sum(axis=-1)
    return (rejects + 0.65 * choice.sum(axis=-1)) / 8


def _clear(delta, floor):
    mean = delta.mean(axis=-1)
    se = delta.std(axis=-1, ddof=1) / np.sqrt(delta.shape[-1])
    return (mean >= floor) & (mean > 2 * se)


def verify(state, choice, cost):
    """Return independent per-model gates for adaptive rechecking."""
    state = np.asarray(state)
    choice = np.asarray(choice)
    cost = np.asarray(cost, dtype=np.float64)
    if state.shape != (4, 256, 24, 8) or state.dtype.kind not in "iu":
        raise ValueError("invalid endpoint table")
    if np.any((state < 0) | (state > 3)):
        raise ValueError("invalid endpoint state")
    if choice.shape != (2, 14, 4, 256, 8) or choice.dtype != np.bool_:
        raise ValueError("invalid decisions")
    if np.any(choice[..., 0] != choice[:, :, :1, :, 0]):
        raise ValueError("group 17 decisions differ across worlds")
    if cost.shape != (2, 14, 4, 256) or not np.isfinite(cost).all():
        raise ValueError("invalid cost table")
    replay = _costs(state, choice)
    if np.max(np.abs(replay - cost)) > 1e-12:
        raise ValueError("endpoint replay does not match cost")

    saving = replay - replay[:, :1]
    safe = (saving.mean(axis=-1) >= -0.05).all(axis=-1)
    # Average the four conditions within each stream before computing its SE.
    average = saving.mean(axis=2)
    reuse = choice[:, 0].mean(axis=-1)
    distinguish = _clear(reuse[:, 1] - reuse[:, 0], 0.20)
    robust = distinguish & safe[:, 2] & _clear(saving[:, 2, 1], 0.05)
    direct = safe[:, 7:] & _clear(average[:, 7:], 0.05)
    return {
        "improved": safe[:, 1] & _clear(saving[:, 1, 3], 0.05),
        "mixing": _clear(average[:, 3], 0.01),
        "robust": robust,
        "unique": robust & direct.all(axis=1),
        "distinguish": distinguish,
    }
