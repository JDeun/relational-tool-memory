"""R8259. Independent check of the learned query discount and reader controls."""

import numpy as np


def _lead(total):
    # Keep the adaptive rule read and opposite reply out of the direct pool.
    direct = total[..., 9:33].max(axis=-1, keepdims=True)
    controls = np.concatenate(
        (total[..., [1, 4, 6, 7, 33, 2, 8]], direct, total[..., 34:35]), axis=-1
    )
    return total[..., :1] - controls


def check(actions, target, keep, group, restored, general, z):
    """Rebuild registered metrics without relying on additional archive fields."""
    if actions.shape != (2, 128, 8, 35) or actions.dtype.kind != "b":
        raise ValueError("Expected Boolean actions for 35 readers")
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
        raise ValueError("Retain seven decisions per model and wording")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight wordings per family")
    if any(x.shape != (2,) or x.dtype.kind != "b" for x in (restored, general)):
        raise ValueError("Expected two Boolean flags per preservation check")

    errors = (actions != target[None, :, :, None]) & keep[..., None]
    rows = 896 - errors.sum(axis=(1, 2), dtype=np.int64)
    wins = ~errors.any(axis=2)
    counts = wins.sum(axis=1, dtype=np.int64)
    adaptive, unchecked, nearest = wins[..., 0], wins[..., 7], wins[..., 10]
    lead = _lead(counts)
    # Draw whole families and select the direct maximum after pooling languages.
    family = np.stack([wins[:, group == g].sum(axis=1) for g in range(16)], axis=1)
    draw = np.random.default_rng(825404).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    frequency = (draw.reshape(4096, 16, 1) == np.arange(16)).sum(axis=1)
    interval = np.percentile(
        _lead(frequency @ family) / 128, [2.5, 97.5], axis=1
    ).transpose(1, 2, 0)
    passed = (lead >= (2, 2, 8, 8, 8, 2, 2, 2, 2)) & (interval[..., 0] > 0)
    improved = passed[:, :2].all(axis=1)
    evidence = passed[:, 2:5].all(axis=1) & restored & general
    result = {
        "counts": counts,
        "rows": rows,
        "lost": (~adaptive & unchecked).sum(axis=1),
        "rescued": (adaptive & ~unchecked).sum(axis=1),
        "fixedDirect": (adaptive & ~nearest).sum(axis=1),
        "harmedDirect": (~adaptive & nearest).sum(axis=1),
        "delta": lead / 128,
        "interval": interval,
        "improved": improved,
        "evidence": evidence,
        "internal": improved
        & evidence
        & passed[:, 5:].all(axis=1)
        & (counts[:, 0] > counts[:, 3]),
    }
    for key, value in result.items():
        archive = np.asarray(z[key])
        if archive.shape != value.shape or archive.dtype.kind != value.dtype.kind:
            raise AssertionError(f"Invalid shape or type for {key}")
        np.testing.assert_allclose(archive, value, atol=1e-12, rtol=0, err_msg=key)
    return result
