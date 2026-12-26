"""R8287. Paired permission decisions and the effect of the selected writes."""

import numpy as np

METHODS = ("ridge", "cosine", "always", "never")


def _with_controls(flags):
    return np.column_stack(
        (flags, np.ones(len(flags), bool), np.zeros(len(flags), bool))
    )


def _effects(allow, top, kl):
    changed = (top[:, 0] != top[:, 1])[:, None] & allow
    divergence = np.where(allow, kl[:, None], 0.0)
    return changed.sum(0, dtype=np.int64), divergence.T.copy().mean(1, dtype=np.float64)


def metrics(allowed, ordinary, base, active, top, kl, target, family, template, equal):
    """Count enabled, revoked and joint hits, then check the enabled task and KL.

    Method order is ridge, cosine, always, never. For interference the last
    axis is revoked, ordinary. Template IDs are local to each language.
    """
    allowed, ordinary, base, active, equal = map(
        np.asarray, (allowed, ordinary, base, active, equal)
    )
    for x, shape in (
        (allowed, (128, 2, 2)),
        (ordinary, (120, 2)),
        (base, (128, 2)),
        (active, (128, 2)),
        (equal, (128,)),
    ):
        if x.shape != shape or x.dtype.kind != "b":
            raise ValueError(f"Expected boolean array of shape {shape}")
    top, kl, target, family, template = map(
        np.asarray, (top, kl, target, family, template)
    )
    if top.shape != (248, 2) or top.dtype.kind not in "iu" or (top < 0).any():
        raise ValueError("Expected nonnegative token IDs before and after writing")
    if (
        kl.shape != (248,)
        or kl.dtype.kind != "f"
        or not np.isfinite(kl).all()
        or (kl < 0).any()
    ):
        raise ValueError("Expected finite nonnegative KL divergences")
    for x, n in ((target, 2), (family, 16), (template, 4)):
        if (
            x.shape != (128,)
            or x.dtype.kind not in "iu"
            or not np.isin(x, np.arange(n)).all()
        ):
            raise ValueError(f"Expected 128 integer values from 0 through {n - 1}")
    lang = family.astype(int) // 8
    pair = lang * 4 + template.astype(int)
    if not np.array_equal(
        np.sort(family), np.repeat(np.arange(16), 8)
    ) or not np.array_equal(np.sort(pair), np.repeat(np.arange(8), 16)):
        raise ValueError("Unbalanced families or language-specific templates")

    enable = _with_controls(allowed[:, 1])
    revoke = _with_controls(allowed[:, 0])
    paired = enable & ~revoke
    hits = np.stack((enable, ~revoke, paired), axis=-1)
    counts = hits.sum(axis=0, dtype=np.int64)
    by_template = np.stack(
        [hits[pair == i].sum(0, dtype=np.int64) for i in range(8)]
    ).reshape(2, 4, 4, 3)

    # A repaired error elsewhere must not offset the loss of an earlier success.
    actual = np.where(enable, active[:, 1, None], base[:, 1, None]) == target[:, None]
    benchmark = actual[:, 2:3]
    lost = (benchmark & ~actual).sum(0, dtype=np.int64)
    effects = (
        _effects(revoke, top[:128], kl[:128]),
        _effects(_with_controls(ordinary), top[128:], kl[128:]),
    )
    changes, divergence = (np.stack(col, axis=1) for col in zip(*effects, strict=True))
    preserved = (changes <= 1) & (divergence <= 0.01)
    gates = (100 * counts >= 128 * np.array([95, 95, 90])).all(axis=1)
    eligible = gates & (lost <= 1) & preserved.all(axis=1)

    # The same draw contains both languages and all wordings in a family.
    diff = paired[:, 0].astype(np.int64) - paired[:, 1]
    blocks = np.array([diff[family % 8 == k].sum() for k in range(8)])
    draw = np.random.default_rng(828704).integers(8, size=(4096, 8))
    interval = np.quantile(blocks[draw].sum(axis=1) / 128, (0.025, 0.975))
    delta = np.asarray(diff.mean())
    return {
        "counts": counts,
        "correct": actual.sum(0, dtype=np.int64),
        "retained": (benchmark & actual).sum(0, dtype=np.int64),
        "lost": lost,
        "gained": (~benchmark & actual).sum(0, dtype=np.int64),
        "changes": changes,
        "kl": divergence,
        "preserved": preserved,
        "eligible": eligible,
        "delta": delta,
        "interval": interval,
        "pass": np.asarray(eligible[0] & (delta >= 0.05) & (interval[0] > 0)),
        "byLanguage": by_template.sum(axis=1),
        "byTemplate": by_template,
        "equalCounts": hits[equal].sum(0, dtype=np.int64),
        "equalN": np.asarray(equal.sum(dtype=np.int64)),
    }
