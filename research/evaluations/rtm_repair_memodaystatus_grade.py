"""R8657. Cross family and account draws without breaking four-state episodes."""

import numpy as np

SEED = 865703
METRICS = ("overall", "different", "joint")


def _inputs(pred, target, status):
    p, y, s = map(np.asarray, (pred, target, status))
    if (
        p.ndim != 6
        or p.shape[:2] != (2, 3)
        or p.shape[2] < 2
        or p.shape[3:] != (256, 32, 4)
        or y.shape != (256, 32, 4)
        or any(x.dtype != np.int64 or x.min() < 0 or x.max() > 7 for x in (p, y))
    ):
        raise ValueError("Expected at least two complete panels of day codes")
    if (
        s.shape != (32, 4, 2)
        or s.dtype.kind not in "biuf"
        or not np.all((s == 0) | (s == 1))
        or not np.all(np.sort(2 * s[..., 0] + s[..., 1], axis=1) == np.arange(4))
    ):
        raise ValueError("Each account must contain all four binary status pairs")
    return p, y, s


def _interval(cells, size):
    """Resample the paired arm gaps via a product of two frequency vectors."""
    rng = np.random.default_rng(SEED)
    draws = rng.integers(32, size=(4096, 2, 32))
    delta = cells[:, :, :1] - cells[:, :, 1:]
    rows = delta.reshape(-1, 1024).astype(np.float64)
    sampled = np.empty((len(draws), len(rows)))
    eye = np.eye(32)
    for i in range(0, len(draws), 128):
        freq = eye[draws[i : i + 128]].sum(axis=2)
        outer = freq[:, 0, :, None] * freq[:, 1, None, :]
        sampled[i : i + 128] = outer.reshape(-1, 1024) @ rows.T
    gaps = sampled.reshape(-1, *delta.shape[:3]) / size
    return np.moveaxis(np.quantile(gaps, (0.025, 0.975), axis=0), 0, -1)


def grade(pred, target, status):
    """Keep all rules, languages and state combinations of each sampled unit."""
    pred, target, status = _inputs(pred, target, status)
    hit = (pred == target).reshape(*pred.shape[:3], 32, 2, 4, 32, 4)
    different = status[..., 0] != status[..., 1]
    # Model × seed × metric × method × family × language × account.
    counts = np.stack(
        (
            hit.sum(axis=(5, 7)),
            hit.sum(axis=(5, 7), where=different),
            hit.all(axis=7).sum(axis=5),
        ),
        axis=2,
    )
    denom = np.array([4, 2, 1])[:, None] * 256 * 32
    cells = counts.sum(axis=(1, 5))
    totals = cells.sum(axis=(-1, -2))
    languages = counts.sum(axis=(1, 4, 6)).transpose(0, 3, 1, 2)
    return {
        "target": target,
        "rate": totals / (3 * denom),
        "bySeed": counts.sum(axis=(4, 5, 6)) / denom,
        "byLanguage": languages / (3 * denom // 2),
        "delta": (totals[..., :1] - totals[..., 1:]) / (3 * denom),
        "interval": _interval(cells, 3 * denom),
    }


def recount(pred, target, status):
    """Count errors per episode and draw explicit crossed family/account IDs."""
    pred, target, status = _inputs(pred, target, status)
    methods = pred.shape[2]
    wrong = pred != target
    all_errors = wrong.sum(axis=-1)
    rows, states = np.nonzero(status.sum(axis=-1) == 1)
    diff_errors = wrong[..., rows, states].reshape(*wrong.shape[:-1], 2).sum(axis=-1)
    lang = np.arange(256) // 4 % 2
    cells = np.empty((32, 32, 2, 3, methods), dtype=np.float64)
    seeds = np.empty((2, 3, 3, methods))
    languages = np.empty((2, 2, 3, methods))
    sizes = np.empty((3, 1))
    for metric, (errors, trials) in enumerate(
        ((all_errors, 4), (diff_errors, 2), (all_errors > 0, 1))
    ):
        successes = trials - errors
        sizes[metric] = trials * 256 * 32 * 3
        seeds[:, :, metric] = successes.mean(axis=(3, 4)) / trials
        for j in (0, 1):
            languages[:, j, metric] = (
                successes[:, :, :, lang == j].mean(axis=(1, 3, 4)) / trials
            )
        by_prompt = successes.sum(axis=1)
        for family in range(32):
            counts = by_prompt[:, :, 8 * family : 8 * family + 8].sum(axis=2)
            cells[family, :, :, metric] = counts.transpose(2, 0, 1)

    totals = cells.sum(axis=(0, 1))
    rng = np.random.default_rng(SEED)
    gaps = np.empty((4096, 2, 3, methods - 1))
    for batch in np.split(gaps, 16):
        draw = rng.integers(32, size=(len(batch), 2, 32))
        ids = 32 * draw[:, 0, :, None] + draw[:, 1, None, :]
        hist = np.stack([np.bincount(v.ravel(), minlength=1024) for v in ids])
        result = (hist @ cells.reshape(1024, -1)).reshape(-1, 2, 3, methods)
        batch[:] = (result[..., :1] - result[..., 1:]) / sizes
    return {
        "target": target,
        "rate": totals / sizes,
        "bySeed": seeds,
        "byLanguage": languages,
        "delta": (totals[..., :1] - totals[..., 1:]) / sizes,
        "interval": np.percentile(gaps, (2.5, 97.5), axis=0).transpose(1, 2, 3, 0),
    }
