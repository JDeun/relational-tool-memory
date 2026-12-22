"""R8247. Reconstruct the pre-write gate from the two frozen action paths."""

import numpy as np


def _validate(allow, top, kl, actions, target, keep, group):
    for x, shape in (
        (allow, (2, 1144)),
        (actions, (2, 128, 8, 2)),
        (keep, (2, 128, 8)),
    ):
        if x.shape != shape or x.dtype.kind != "b":
            raise ValueError(f"Expected Boolean array with shape {shape}")
    if not (keep.sum(axis=2) == 7).all():
        raise ValueError("Expected seven retained decisions per wording")
    if top.shape != (2, 120, 2) or top.dtype.kind not in "iu" or (top < 0).any():
        raise ValueError("Expected nonnegative token identifiers")
    if (
        kl.shape != (2, 120)
        or kl.dtype != np.float64
        or not np.isfinite(kl).all()
        or (kl < 0).any()
    ):
        raise ValueError("Expected finite nonnegative KL divergence")
    if (
        target.shape != (128, 8)
        or target.dtype.kind not in "iu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Expected binary targets")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected 16 families with eight wordings each")


def check(allow, top, kl, actions, target, keep, group, score):
    """Audit tool performance and general-prompt interference independently."""
    _validate(allow, top, kl, actions, target, keep, group)
    tool = allow[:, :1024].reshape(2, 128, 8)
    general = allow[:, 1024:]
    retained = (tool & keep).sum(axis=(1, 2))
    active, disabled = np.moveaxis(actions, -1, 0)
    gated = np.where(tool, active, disabled)
    paths = np.stack((gated, active, disabled), axis=-1)
    exact = ((paths == target[None, :, :, None]) | ~keep[..., None]).all(axis=2)
    counts = exact.sum(axis=1)
    lost = (exact[..., 1] & ~exact[..., 0]).sum(axis=1)

    gain = exact[..., 0].astype(np.int64) - exact[..., 2]
    family = gain[:, group.argsort()].reshape(2, 16, 8).sum(axis=-1)
    draw = np.random.default_rng(824504).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    leads = family[:, draw].sum(axis=(2, 3)) / 128
    interval = np.percentile(leads, [2.5, 97.5], axis=1).T
    delta = gain.mean(axis=1)
    useful = (
        (100 * retained >= 99 * 896)
        & (lost == 0)
        & (delta >= 8 / 128)
        & (interval[:, 0] > 0)
    )

    # A disabled write leaves the original distribution intact. Its KL
    # contribution is zero, but the prompt stays in the denominator.
    changes = (general & (top[..., 0] != top[..., 1])).sum(axis=1)
    mean_kl = np.where(general, kl, 0).mean(axis=1)
    original = kl.mean(axis=1)
    preserved = (100 * changes <= 120) & (mean_kl <= 0.01)
    result = {
        "retained": retained,
        "generalAllowed": general.sum(axis=1),
        "counts": counts,
        "lost": lost,
        "delta": delta,
        "interval": interval,
        "changes": changes,
        "meanKL": mean_kl,
        "useful": useful,
        "preserved": preserved,
        "improved": useful & preserved & (original > 0) & (2 * mean_kl <= original),
    }
    for name, value in result.items():
        saved = np.asarray(score[name])
        if saved.shape != value.shape or saved.dtype.kind != value.dtype.kind:
            raise AssertionError(f"Invalid shape or type for {name}")
        np.testing.assert_allclose(saved, value, atol=1e-12, rtol=0, err_msg=name)
    return result
