"""R8397. Check historical holds on every leaf and reconstruct the four forks."""

import numpy as np
from rtm_repair_memomatrix_recount import _verify


def _worlds(public):
    """Reconstruct matched delivery days without SQL or saved target labels."""
    n = len(public["h"])
    rows = np.arange(n)
    rng = np.random.default_rng(839202)
    a = rng.integers(4, size=(n, 4, 8))
    old = rng.integers(4, size=n)
    changed = rng.integers(4, size=(n, 8)) == 0
    previous = a[rows, old]
    h = (previous + changed * rng.integers(1, 4, size=(n, 8))) % 4
    _verify(public, {"a": a, "h": h})
    switched = (old + rng.integers(1, 4, size=n)) % 4
    other = a[rows, switched]
    y = np.stack((previous, h, other, np.where(changed, h, other)), axis=1)
    return y, changed[:, 4:]


def _audit(public, policy):
    """Only the single path reproducing both archived receipts can be edited."""
    h, first, second = (public[k] for k in ("h", "first", "second"))
    rows = np.arange(len(h))
    if (
        first.shape != (len(h),)
        or second.shape != (len(h), 4)
        or np.any(first[:, None] == second)
        or any(
            x.dtype.kind not in "iu" or not np.isin(x, np.arange(4)).all()
            for x in (first, second)
        )
    ):
        raise ValueError("Invalid two-probe tree")
    choices = policy["choices"]
    if (
        choices.shape != (2, len(h), 21, 4, 5)
        or choices.dtype != np.uint8
        or np.any(choices >= 4)
        or policy["guarded"].dtype != np.uint8
    ):
        raise ValueError("Invalid delivery predictions")
    if (choices[..., 4] != h[None, :, None, 4:]).any():
        raise AssertionError("Historical copy changed")
    expected = np.empty_like(choices[:, :, 5:])
    for r, s in np.ndindex(4, 4):
        matched = (h[rows, first] == r) & (h[rows, second[:, r]] == s)
        one = choices[:, :, 1 + r]
        retain = matched[None, :, None, None] & (one == h[None, :, 4:, None])
        leaf = 4 * r + s
        expected[:, :, leaf] = np.where(retain, one, choices[:, :, 5 + leaf])
    _verify(policy, {"guarded": expected})
    return expected


def _hits(public, policy, y):
    guarded = _audit(public, policy)
    first, second = public["first"], public["second"]
    r = np.take_along_axis(y, first[:, None, None], axis=2)[..., 0]
    follow = np.take_along_axis(second, r, axis=1)
    s = np.take_along_axis(y, follow[..., None], axis=2)[..., 0]
    leaf = np.arange(16).reshape(4, 4)[r, s]
    rows = np.arange(len(y))[:, None]
    choices = policy["choices"]
    target = y[None, :, :, 4:, None]
    return np.stack(
        (
            guarded[:, rows, leaf] == target,
            choices[:, rows, 5 + leaf] == target,
            choices[:, rows, 1 + r] == target,
        ),
        axis=1,
    )


def _bootstrap(hit, flags):
    """Keep all forks together. Refit the strongest rival in each draw."""
    n = len(flags)
    overall = hit.sum(axis=(3, 4))
    counts = overall.sum(axis=2)
    stable = (hit[:, :, :, :2, :, 0] & flags[:, None, :]).sum(axis=-1)
    change = stable[:, :2] - stable[:, 2:]
    # Each profile supplies 16 outcomes overall but a variable number of
    # exceptional targets. Reconstruct both denominators in the same draw.
    records = np.column_stack(
        (
            overall.transpose(2, 0, 1, 3).reshape(n, -1),
            change.transpose(2, 0, 1, 3).reshape(n, -1),
            flags.sum(axis=1),
        )
    ).astype(float)
    totals = np.empty((4097, records.shape[1]))
    totals[0] = records.sum(axis=0)
    rng = np.random.default_rng(839604)
    for start in range(1, 4097, 128):
        draws = rng.integers(n, size=(128, n))
        weights = np.empty((128, n))
        for i, sample in enumerate(draws):
            weights[i] = np.bincount(sample, minlength=n)
        totals[start : start + 128] = weights @ records

    valid = totals[:, -1] > 0
    if not valid[0] or not valid[1:].any():
        raise ValueError("No support for historical exceptions")
    rates = totals[:, :30].reshape(-1, 2, 3, 5) / (16 * n)
    subject = rates[:, :, :2, 0]
    strongest = rates[:, :, :2, 1:].max(axis=(2, 3))
    contrasts = np.full((4097, 2, 2, 5), np.nan)
    contrasts[..., 0] = subject - rates[:, :, 2:3, 0]
    contrasts[valid, ..., 1:3] = (totals[valid, 30:-1] / totals[valid, -1:]).reshape(
        -1, 2, 2, 2
    )
    contrasts[..., 3] = subject - rates[:, :, 1:2, 0]
    contrasts[..., 4] = subject - strongest[..., None]
    limits = np.nanpercentile(contrasts[1:], (2.5, 97.5), axis=0)
    return {
        "counts": counts,
        "delta": contrasts[0],
        "interval": np.moveaxis(limits, 0, -1),
    }


def recount(public, policy, score):
    """Check the frozen policy and paired contrasts on 4096 held-out histories."""
    if len(public["h"]) != 4096:
        raise ValueError("Expected 4096 histories")
    y, flags = _worlds(public)
    result = _bootstrap(_hits(public, policy, y), flags)
    _verify(
        score,
        {
            "accuracy": result["counts"] / (16 * len(y)),
            "delta": result["delta"],
            "interval": result["interval"],
        },
        atol=1e-12,
    )
    return result
