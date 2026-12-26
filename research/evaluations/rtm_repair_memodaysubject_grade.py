"""R8681. Accuracy by subject conflict, resampling whole bilingual families."""

import numpy as np

METRICS = ("overall", "conflict", "agreement")
SEED = 868104


def _inputs(pred, target, conflict):
    p, y, c = map(np.asarray, (pred, target, conflict))
    shape = (256, 32, 4)
    for days, expected in ((p, (2, 3, 17, *shape)), (y, shape)):
        if (
            days.shape != expected
            or days.dtype != np.int64
            or days.min() < 0
            or days.max() > 7
        ):
            raise ValueError("Expected complete panels of int64 day codes in [0, 7]")
    if c.shape != shape or c.dtype != np.bool_ or not (c.sum(axis=-1) == 2).all():
        raise ValueError("Expected two conflicting states per notice and account")
    return p, y, c


def grade(pred, target, conflict):
    """Count hits by canonical notice and weight paired gaps by family frequency."""
    pred, target, conflict = _inputs(pred, target, conflict)
    hit = pred == target
    all_hits = hit.sum(axis=(-2, -1))
    disputed = hit.sum(axis=(-2, -1), where=conflict)
    # Model, seed, metric, arm, family, language, rule.
    counts = np.stack((all_hits, disputed, all_hits - disputed), axis=2)
    counts = counts.reshape(2, 3, 3, 17, 32, 2, 4)
    denom = np.array([4, 2, 2])[:, None] * 256 * 32
    by_family = counts.sum(axis=(1, 5, 6))
    totals = by_family.sum(axis=-1)
    gaps = by_family[..., :1, :] - by_family[..., 1:, :]

    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    frequency = np.zeros((4096, 32), dtype=np.int64)
    np.add.at(frequency, (np.arange(4096)[:, None], draws), 1)
    samples = (gaps @ frequency.T) / (3 * denom[..., None])
    return {
        "rate": totals / (3 * denom),
        "byLanguage": counts.sum(axis=(1, 4, 6)).transpose(0, 3, 1, 2)
        / (3 * denom // 2),
        "bySeed": counts.sum(axis=(4, 5, 6)) / denom,
        "delta": (totals[..., :1] - totals[..., 1:]) / (3 * denom),
        "interval": np.moveaxis(np.quantile(samples, (0.025, 0.975), axis=-1), 0, -1),
    }


def recount(pred, target, conflict):
    """Count errors in disjoint state sets, then gather the sampled families."""
    pred, target, conflict = _inputs(pred, target, conflict)
    wrong = pred != target
    # Each four-rule block contains 256 observations per group and seed.
    cells = np.empty((32, 2, 2, 3, 3, 17))
    for block in range(64):
        rows = slice(4 * block, 4 * (block + 1))
        panel = wrong[..., rows, :, :]
        groups = cells[block // 2, block % 2]
        for k, mask in enumerate((conflict[rows], ~conflict[rows]), start=1):
            groups[:, :, k] = 1 - panel[..., mask].mean(axis=-1)
        groups[:, :, 0] = (groups[:, :, 1] + groups[:, :, 2]) / 2

    # Keep the three seeds paired when drawing each entire bilingual family.
    diff = cells[..., :1] - cells[..., 1:]
    family_gap = diff.sum(axis=(1, 3))
    rng = np.random.default_rng(SEED)
    samples = np.empty((4096, 2, 3, 16))
    for batch in np.split(samples, 32):
        ids = rng.integers(32, size=(len(batch), 32))
        batch[:] = family_gap[ids].sum(axis=1) / (32 * 2 * 3)
    return {
        "rate": cells.mean(axis=(0, 1, 3)),
        "byLanguage": cells.mean(axis=(0, 3)).swapaxes(0, 1),
        "bySeed": cells.mean(axis=(0, 1)),
        "delta": diff.mean(axis=(0, 1, 3)),
        "interval": np.percentile(samples, (2.5, 97.5), axis=0).transpose(1, 2, 3, 0),
    }
