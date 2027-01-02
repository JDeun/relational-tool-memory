"""R8238. Independently verify action-level and complete-rule comparisons."""

import numpy as np


def _lead(counts):
    direct = counts[..., 21:45].max(axis=-1, keepdims=True)
    rivals = np.concatenate((counts[..., [12, 2, 6, 4]], direct), axis=-1)
    return counts[..., :1] - rivals


def check(actions, target, keep, group, score):
    """Reconstruct every score from held-out decisions and paired family draws."""
    if actions.shape != (2, 128, 8, 45) or actions.dtype.kind != "b":
        raise ValueError("Expected Boolean decisions from 45 readers")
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
        raise ValueError("Expected eight wordings per family")

    # An incorrect action at the already observed diagnostic is immaterial.
    errors = (actions != target[None, :, :, None]) & keep[..., None]
    rows = 128 * 7 - errors.sum(axis=(1, 2), dtype=np.int64)
    joint = ~errors.any(axis=2)
    counts = joint.sum(axis=1, dtype=np.int64)
    family = np.stack([joint[:, group == i].sum(axis=1) for i in range(16)], axis=1)
    draws = np.random.default_rng(823604).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    # Aggregate both languages before finding the best direct method in a draw.
    multiplicity = (draws.reshape(4096, 16, 1) == np.arange(16)).sum(axis=1)
    gains = _lead(multiplicity @ family)
    interval = np.percentile(gains / 128, [2.5, 97.5], axis=1).transpose(1, 2, 0)
    lead = _lead(counts)
    passed = (lead >= (8, 8, 2, 2, 2)) & (interval[..., 0] > 0)
    result = {
        "counts": counts,
        "rows": rows,
        "delta": lead / 128,
        "interval": interval,
        "readLoss": passed[:, 0],
        "learned": passed[:, 1],
        "distinct": passed[:, 2:].all(axis=1),
    }
    for name, value in result.items():
        saved = np.asarray(score[name])
        if saved.shape != value.shape or saved.dtype.kind != value.dtype.kind:
            raise AssertionError(f"Invalid shape or type for {name}")
        np.testing.assert_allclose(saved, value, atol=1e-12, rtol=0, err_msg=name)
    return result
