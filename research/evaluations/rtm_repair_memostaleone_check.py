"""R8262. Reconstruct the cost of one corrupted record and the effect of a check."""

import numpy as np


def _contrast(total):
    # Compare the best complete direct reader on a draw, not on each wording.
    best = total[..., 6:].max(axis=-1, keepdims=True)
    return total[..., :1] - np.concatenate((total[..., 1:5], best), axis=-1)


def check(actions, target, keep, group, restored, z):
    """Verify seven-state joint outcomes, row counts and paired confidence bounds."""
    if actions.shape != (2, 128, 8, 30) or actions.dtype.kind != "b":
        raise ValueError("Expected Boolean actions for 30 readers")
    if (
        target.shape != (128, 8)
        or target.dtype.kind not in "iu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Expected binary integer targets")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(axis=2) == 7).all()
    ):
        raise ValueError("Retain exactly seven decisions per model and wording")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected 16 families of eight wordings")
    if restored.shape != (2,) or restored.dtype.kind != "b":
        raise ValueError("Expected one Boolean restoration check per model")

    errors = (actions != target[None, :, :, None]) & keep[..., None]
    rows = 896 - errors.sum(axis=(1, 2), dtype=np.int64)
    success = ~errors.any(axis=2)
    counts = success.sum(axis=1, dtype=np.int64)
    adaptive, unchecked, clean = success[..., 0], success[..., 1], success[..., 5]
    lead = _contrast(counts)
    totals = np.stack([success[:, group == i].sum(axis=1) for i in range(16)], axis=1)
    draw = np.random.default_rng(826004).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    freq = (draw.reshape(4096, 16, 1) == np.arange(16)).sum(axis=1)
    sample = _contrast(freq @ totals) / 128
    interval = np.percentile(sample, [2.5, 97.5], axis=1).transpose(1, 2, 0)
    passed = (lead >= (8, 8, 2, 2, 2)) & (interval[..., 0] > 0)
    recovery = restored & passed[:, :2].all(axis=1)
    result = {
        "counts": counts,
        "rows": rows,
        "lost": (clean & ~adaptive).sum(axis=1),
        "gained": (adaptive & ~clean).sum(axis=1),
        "rescued": (adaptive & ~unchecked).sum(axis=1),
        "hurt": (unchecked & ~adaptive).sum(axis=1),
        "delta": lead / 128,
        "interval": interval,
        "recovery": recovery,
        "advantage": recovery & passed[:, 2:].all(axis=1),
    }
    for key, expected in result.items():
        actual = np.asarray(z[key])
        if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
            raise AssertionError(f"Invalid shape or type for {key}")
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, err_msg=key)
    return result
