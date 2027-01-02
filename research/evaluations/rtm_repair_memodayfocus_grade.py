"""R8702. Independent family draws within English and Korean notices."""

import numpy as np

METRICS = ("overall", "conflict", "agreement")
SEED = 870204


def _inputs(pred, target, conflict):
    p, y, c = map(np.asarray, (pred, target, conflict))
    shape = (256, 32, 4)
    for days, expected in ((p, (2, 3, 18, *shape)), (y, shape)):
        if (
            days.shape != expected
            or days.dtype != np.int64
            or days.min() < 0
            or days.max() > 7
        ):
            raise ValueError(
                "Expected 18 int64 prediction panels and day codes in [0, 7]"
            )
    if c.shape != shape or c.dtype != np.bool_ or not (c.sum(axis=-1) == 2).all():
        raise ValueError("Expected two conflicting states per notice and account")
    return p, y, c


def grade(pred, target, conflict):
    """Count hits and bootstrap paired arm gaps within each language."""
    pred, target, conflict = _inputs(pred, target, conflict)
    hit = pred == target
    totals = hit.sum(axis=(-2, -1))
    disputed = hit.sum(axis=(-2, -1), where=conflict)
    counts = np.stack((totals, disputed, totals - disputed), axis=2)
    # Model, seed, metric, arm, family, language, rule.
    counts = counts.reshape(2, 3, 3, 18, 32, 2, 4)
    denom = np.array([4, 2, 2])[:, None] * 256 * 32
    by_family = counts.sum(axis=(1, 6)).swapaxes(-2, -1)
    total = by_family.sum(axis=(-2, -1))
    gaps = by_family[:, :, :1] - by_family[:, :, 1:]

    draws = np.random.default_rng(SEED).integers(32, size=(4096, 2, 32))
    freq = np.zeros((4096, 2, 32), dtype=np.int64)
    np.add.at(freq, (np.arange(4096)[:, None, None], np.arange(2)[:, None], draws), 1)
    gap_sum = gaps.reshape(2, 3, 17, 64) @ freq.reshape(4096, 64).T
    samples = gap_sum / (3 * denom[..., None])
    return {
        "rate": total / (3 * denom),
        "byLanguage": by_family.sum(axis=-1).transpose(0, 3, 1, 2) / (3 * denom // 2),
        "bySeed": counts.sum(axis=(4, 5, 6)) / denom,
        "delta": (total[..., :1] - total[..., 1:]) / (3 * denom),
        "interval": np.moveaxis(np.quantile(samples, (0.025, 0.975), axis=-1), 0, -1),
    }


def recount(pred, target, conflict):
    """Count errors in four-rule blocks, then explicitly gather each language."""
    pred, target, conflict = _inputs(pred, target, conflict)
    wrong = pred != target
    # Language, family, model, seed, metric, arm.
    cells = np.empty((2, 32, 2, 3, 3, 18))
    for block in range(64):
        rows = slice(4 * block, 4 * (block + 1))
        panel = wrong[..., rows, :, :]
        groups = cells[block % 2, block // 2]
        for k, mask in enumerate((conflict[rows], ~conflict[rows]), start=1):
            groups[:, :, k] = 1 - panel[..., mask].mean(axis=-1)
        groups[:, :, 0] = (groups[:, :, 1] + groups[:, :, 2]) / 2

    diff = cells[..., :1] - cells[..., 1:]
    family_gap = diff.sum(axis=3)
    rng = np.random.default_rng(SEED)
    samples = np.empty((4096, 2, 3, 17))
    for batch in np.split(samples, 32):
        ids = rng.integers(32, size=(len(batch), 2, 32))
        en = family_gap[0, ids[:, 0]].sum(axis=1)
        ko = family_gap[1, ids[:, 1]].sum(axis=1)
        batch[:] = (en + ko) / (32 * 2 * 3)
    return {
        "rate": cells.mean(axis=(0, 1, 3)),
        "byLanguage": cells.mean(axis=(1, 3)).swapaxes(0, 1),
        "bySeed": cells.mean(axis=(0, 1)),
        "delta": diff.mean(axis=(0, 1, 3)),
        "interval": np.percentile(samples, (2.5, 97.5), axis=0).transpose(1, 2, 3, 0),
    }
