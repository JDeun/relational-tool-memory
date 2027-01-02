"""R8311. Permission transfer and joint action success by bilingual template."""

import numpy as np


def _validate(allow, actions, direct, target, top, kl, template):
    for x, shape in (
        (allow, (128, 2, 2)),
        (actions, (128, 2, 4)),
        (direct, (128, 11)),
    ):
        if x.shape != shape or x.dtype.kind != "b":
            raise ValueError(f"Expected boolean decisions with shape {shape}")
    if (
        target.shape != (128,)
        or target.dtype.kind not in "biu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Invalid binary targets")
    if top.shape != (128, 2, 2) or top.dtype.kind not in "iu" or (top < 0).any():
        raise ValueError("Invalid revoked token IDs")
    if (
        kl.shape != (128, 2)
        or kl.dtype.kind != "f"
        or not np.isfinite(kl).all()
        or (kl < 0).any()
    ):
        raise ValueError("Invalid revoked KL divergences")
    if (
        template.shape != (128,)
        or template.dtype.kind not in "iu"
        or not np.isin(template, np.arange(12)).all()
    ):
        raise ValueError("Invalid template index")
    sizes = np.bincount(template.astype(int), minlength=12)
    if not np.isin(sizes, (10, 12)).all():
        raise ValueError("Expected 10 or 12 requests in each bilingual template")
    return sizes


def _gaps(counts):
    # Choose the direct comparator after pooling every occurrence of a template.
    other = np.stack(
        (counts[..., 1], counts[..., 2], counts[..., 4:].max(axis=-1), counts[..., 3]),
        axis=-1,
    )
    return counts[..., :1] - other


def metrics(allow, actions, direct, target, top, kl, template):
    """Evaluate a single backbone. Revoked token outputs already include gating."""
    args = tuple(map(np.asarray, (allow, actions, direct, target, top, kl, template)))
    sizes = _validate(*args)
    allow, actions, direct, target, top, kl, template = args
    permitted = allow[..., 1]
    denied = ~allow[..., 0]
    pair = permitted & denied
    counts = np.array(
        [permitted.sum(), denied.sum(), pair.sum(), pair.all(axis=1).sum()],
        dtype=np.int64,
    )
    changes = np.count_nonzero(top[..., 0] != top[..., 1])
    mean_kl = kl.mean(dtype=np.float64)
    transfer = (
        (counts[:3] * 100 >= 256 * np.array([95, 95, 90])).all()
        & (changes <= 2)
        & (mean_kl <= 0.01)
    )

    # The direct decision is shared by the two orders of the same request.
    answers = np.concatenate(
        (actions, np.broadcast_to(direct[:, None], (128, 2, 11))), axis=-1
    )
    success = pair[..., None] & (answers == target[:, None, None])
    grouped = np.zeros((12, 15), np.int64)
    np.add.at(grouped, template, success.sum(axis=1))
    joint = grouped.sum(axis=0)
    delta = _gaps(joint) / 256
    draw = np.random.default_rng(831104).integers(12, size=(4096, 12))
    trials = 2 * sizes[draw].sum(axis=1)
    gains = _gaps(grouped[draw].sum(axis=1)) / trials[:, None]
    interval = np.quantile(gains, [0.025, 0.975], axis=0).T
    passed = (delta >= 0.02) & (interval[:, 0] > 0)
    return {
        "counts": counts,
        "changes": np.asarray(changes),
        "meanKL": np.asarray(mean_kl),
        "transfer": np.asarray(transfer),
        "noRead": np.asarray(denied.all()),
        "joint": joint,
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(passed[:2].all()),
        "internal": np.asarray(passed.all()),
    }
