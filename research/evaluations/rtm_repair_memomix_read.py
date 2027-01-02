"""Combine the paired margins before and after one noisy, same-slot recheck."""

import numpy as np

NAMES = ("mix", "audit", "equal", "replace", "retain")


def _margins(old, fresh):
    old, fresh = np.asarray(old, float), np.asarray(fresh, float)
    if not np.isfinite(old).all() or not np.isfinite(fresh).all():
        raise ValueError("Expected finite paired margins")
    return old, fresh


def _count(x):
    x = np.asarray(x)
    if x.dtype.kind not in "iu" or (x < 0).any() or (x > 12).any():
        raise ValueError("Expected integer audit error counts from 0 through 12")
    return x.astype(float)


def _sign(x):
    return (x > 1e-12).astype(np.int8) - (x < -1e-12).astype(np.int8)


def _mix(old, fresh, i, k):
    # The weights depend on the two selected-source audits alone. Keep exact
    # equality intact at the tolerance boundary when no value has changed.
    a = (13 - i) * (k + 1)
    b = (i + 1) * (13 - k)
    margin = (a * old + b * fresh) / (a + b)
    return _sign(np.where(old == fresh, old, margin))


def decisions(old, fresh, i, k):
    """Return int8 votes on the broadcast inputs, with NAMES as the last axis.

    i and k count errors in the selected record's and recheck's 12 audits.
    The count-only rule retains the original on an audit tie.
    """
    old, fresh = _margins(old, fresh)
    i, k = _count(i), _count(k)
    retain, replace = _sign(old), _sign(fresh)
    votes = np.broadcast_arrays(
        _mix(old, fresh, i, k),
        np.where(i > k, replace, retain),
        _sign((old + fresh) / 2),
        replace,
        retain,
    )
    return np.stack(votes, axis=-1)


def pool(old, fresh, mass):
    """Sum decisions against mass[..., i, k] within a fixed profile and slot.

    Collapse the unselected slot's audit count into mass first. Each leading
    mass index is a separate law, possibly unnormalized. The output has shape
    mass.shape[:-2] + old.shape + (5,). No current truth, returned version
    index, or latent error rate enters the decision rule.
    """
    old, fresh = _margins(old, fresh)
    mass = np.asarray(mass, float)
    if old.shape != fresh.shape:
        raise ValueError("Expected matching paired margin shapes")
    if mass.shape[-2:] != (13, 13) or not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError("Expected nonnegative finite mass over 13 by 13 counts")
    weights = mass.reshape(-1, 169)
    i, k = np.indices((13, 13), dtype=float).reshape(2, 169, 1)
    out = np.empty((weights.shape[0], old.size, len(NAMES)))
    before, after = old.ravel(), fresh.ravel()
    # Only the mixed decision needs all 169 count pairs. Bound the temporary
    # arrays even for both backbones and all readers in the same call.
    for start in range(0, old.size, 1024):
        block = slice(start, start + 1024)
        mixed = _mix(before[block], after[block], i, k)
        out[:, block, 0] = weights @ mixed.astype(float)
    total = weights.sum(1, keepdims=True)
    better = weights[:, (i > k).ravel()].sum(1, keepdims=True)
    retain, replace = _sign(before), _sign(after)
    out[..., 1] = (total - better) * retain + better * replace
    out[..., 2] = total * _sign((before + after) / 2)
    out[..., 3] = total * replace
    out[..., 4] = total * retain
    return out.reshape(mass.shape[:-2] + old.shape + (len(NAMES),))
