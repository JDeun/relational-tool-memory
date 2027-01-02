"""R8293. Paired permission, order robustness and downstream preservation."""

import numpy as np


def _validate(
    allow,
    template,
    language,
    base,
    active,
    target,
    top,
    kl,
    general,
    ordinary_top,
    ordinary_kl,
):
    for x, shape in (
        (allow, (128, 2, 2, 5)),
        (base, (128, 2, 2)),
        (active, (128, 2, 2)),
        (general, (120,)),
    ):
        if x.shape != shape or x.dtype.kind != "b":
            raise ValueError(f"Expected boolean array with shape {shape}")
    if not allow[..., 3].all() or allow[..., 4].any():
        raise ValueError("Invalid always/never control")
    for x, limit in ((template, 12), (language, 2)):
        if (
            x.shape != (128,)
            or x.dtype.kind not in "iu"
            or not np.isin(x, np.arange(limit)).all()
        ):
            raise ValueError("Invalid template or language indices")
    sizes = np.stack(
        [np.bincount(template[language == i].astype(int), minlength=12) for i in (0, 1)]
    )
    if not np.isin(sizes, (5, 6)).all() or not np.array_equal(sizes[0], sizes[1]):
        raise ValueError(
            "Each template must occur five or six times in each language, equally often"
        )
    if (
        target.shape != (128,)
        or target.dtype.kind not in "biu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Expected one binary target per request")
    for ids, divergence, shape in (
        (top, kl, (128, 2)),
        (ordinary_top, ordinary_kl, (120,)),
    ):
        if ids.shape != (*shape, 2) or ids.dtype.kind not in "iu" or (ids < 0).any():
            raise ValueError("Expected paired nonnegative token IDs")
        if (
            divergence.shape != shape
            or divergence.dtype.kind != "f"
            or not np.isfinite(divergence).all()
            or (divergence < 0).any()
        ):
            raise ValueError("Expected finite nonnegative KL divergences")


def metrics(
    allow,
    template,
    language,
    base,
    active,
    target,
    top,
    kl,
    general,
    ordinary_top,
    ordinary_kl,
):
    """Compare internal, suffix, end, always and never, in that order.

    The caller checks actual controlled logits against the chosen path. The
    preservation gate here covers lost successes, token changes and divergence.
    """
    allow, base, active, general = map(np.asarray, (allow, base, active, general))
    template, language, target = map(np.asarray, (template, language, target))
    top, kl = map(np.asarray, (top, kl))
    ordinary_top, ordinary_kl = map(np.asarray, (ordinary_top, ordinary_kl))
    _validate(
        allow,
        template,
        language,
        base,
        active,
        target,
        top,
        kl,
        general,
        ordinary_top,
        ordinary_kl,
    )
    permitted = allow[:, :, 1]
    revoked = allow[:, :, 0]
    pairs = permitted & ~revoked
    # The first three counts have 256 trials. The last needs both orders of
    # the same request and therefore has 128 trials.
    by_request = np.stack(
        (permitted.sum(1), (~revoked).sum(1), pairs.sum(1), pairs.all(1)), axis=-1
    ).astype(np.int64)
    counts = by_request.sum(0)
    by_language = np.stack([by_request[language == i].sum(0) for i in range(2)])
    by_template = np.stack([by_request[template == i].sum(0) for i in range(12)])

    def lead(x):
        trials = x[..., 3, 0, None]  # the always control accepts every enabled row
        return (x[..., :1, 2] - x[..., 1:3, 2]) / trials

    delta = lead(counts)
    draws = np.random.default_rng(829304).integers(12, size=(4096, 12))
    gains = lead(by_template[draws].sum(axis=1))
    interval = np.quantile(gains, (0.025, 0.975), axis=0).T
    accuracy = (100 * counts[0, :3] >= 256 * np.array([95, 95, 90])).all()
    improved = accuracy & (delta >= 0.05).all() & (interval[:, 0] > 0).all()

    output = np.where(permitted, active[:, :, 1, None], base[:, :, 1, None])
    hit = output == target[:, None, None]
    correct = hit.sum((0, 1), dtype=np.int64)
    lost = (hit[..., 3:4] & ~hit).sum((0, 1), dtype=np.int64)
    changes = (revoked & (top[..., 0] != top[..., 1])[..., None]).sum(
        (0, 1), dtype=np.int64
    )
    # A blocked write makes a zero contribution. Average over all prompts.
    divergence = np.array(
        [
            np.where(use, kl, 0.0).mean(dtype=np.float64)
            for use in np.moveaxis(revoked, -1, 0)
        ]
    )
    general_changes = (general & (ordinary_top[:, 0] != ordinary_top[:, 1])).sum(
        dtype=np.int64
    )
    general_kl = np.where(general, ordinary_kl, 0.0).mean(dtype=np.float64)
    preserved = (
        (lost[0] <= 2)
        & (changes[0] <= 2)
        & (divergence[0] <= 0.01)
        & (general_changes <= 1)
        & (general_kl <= 0.01)
    )
    return {
        "counts": counts,
        "byLanguage": by_language,
        "byTemplate": by_template,
        "correct": correct,
        "lost": lost,
        "changes": changes,
        "kl": divergence,
        "generalChanges": np.asarray(general_changes),
        "generalKL": np.asarray(general_kl),
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(improved),
        "preserved": np.asarray(preserved),
        "passed": np.asarray(improved & preserved),
    }
