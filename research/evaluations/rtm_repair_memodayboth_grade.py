"""Paired destination accuracy under independent regional delivery rules."""

import numpy as np

SEED = 864503
METRICS = ("overall", "same", "different")


def _inputs(pred, pairs):
    pred, pairs = np.asarray(pred), np.asarray(pairs)
    if (
        pred.ndim != 5
        or pred.shape[:2] != (2, 3)
        or pred.shape[2] < 2
        or pred.shape[3:] != (512, 32)
        or pairs.shape != (32, 2)
        or any(x.dtype != np.int64 for x in (pred, pairs))
        or (pairs[:, 0] == pairs[:, 1]).any()
        or any(x.min() < 0 or x.max() > 7 for x in (pred, pairs))
    ):
        raise ValueError("Expected at least two complete day panels and distinct dates")
    return pred, pairs


def _interval(cells, denom):
    """Cross the same draws of templates and orders for all paired differences."""
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 2, 32))
    diff = cells[:, :, :1] - cells[:, :, 1:]
    rows = diff.reshape(-1, 1024).astype(np.float64)
    samples = np.empty((len(draws), len(rows)))
    eye = np.eye(32)
    for start in range(0, len(draws), 128):
        weights = eye[draws[start : start + 128]].sum(axis=2)
        outer = weights[:, 0, :, None] * weights[:, 1, None, :]
        samples[start : start + 128] = outer.reshape(128, 1024) @ rows.T
    gaps = samples.reshape(len(draws), *diff.shape[:3]) / denom
    return np.moveaxis(np.quantile(gaps, (0.025, 0.975), axis=0), 0, -1)


def grade(pred, pairs):
    """Score both destinations of the same policy jointly within each order."""
    pred, pairs = _inputs(pred, pairs)
    a, b, destination = np.indices((2, 2, 2))
    source = np.where(destination == 0, a, b).ravel()
    target = pairs.T[np.tile(source, 64)]
    hit = (pred == target).reshape(2, 3, pred.shape[2], 32, 2, 4, 2, 32)
    both = hit.all(axis=6)
    # Keep one count per model, seed, metric, arm, template, language and order.
    counts = np.stack(
        (
            hit.sum(axis=(5, 6)),
            both.take([0, 3], axis=5).sum(axis=5),
            both.take([1, 2], axis=5).sum(axis=5),
        ),
        axis=2,
    )
    denom = np.array([512, 128, 128])[:, None] * 32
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


def recount(pred, pairs):
    """Join adjacent destinations and resample explicit template/order cell IDs."""
    pred, pairs = _inputs(pred, pairs)
    ids = np.arange(512)
    left, right = (ids // 4) % 2, (ids // 2) % 2
    target = np.empty((512, 32), dtype=np.int64)
    target[::2] = pairs[:, left[::2]].T
    target[1::2] = pairs[:, right[1::2]].T
    hits = pred == target
    same = ids[(ids % 2 == 0) & (left == right)]
    different = ids[(ids % 2 == 0) & (left != right)]
    arms = pred.shape[2]
    cells = np.empty((32, 32, 2, 3, arms))
    by_seed = np.empty((2, 3, 3, arms))
    by_language = np.empty((2, 2, 3, arms))
    size = np.empty((3, 1))
    for m, indices in enumerate((ids, same, different)):
        success = hits if m == 0 else hits[..., indices, :] & hits[..., indices + 1, :]
        by_seed[:, :, m] = success.mean(axis=(-1, -2))
        size[m] = 3 * len(indices) * 32
        for lang in (0, 1):
            selected = success[..., indices // 8 % 2 == lang, :]
            by_language[:, lang, m] = selected.mean(axis=(1, 3, 4))
        for template in range(32):
            selected = success[..., indices // 16 == template, :]
            cells[template, :, :, m] = selected.sum(axis=(1, 3)).transpose(2, 0, 1)

    totals = cells.sum(axis=(0, 1))
    samples = np.empty((4096, 2, 3, arms - 1))
    rng = np.random.default_rng(SEED)
    for block in np.split(samples, 16):
        draw = rng.integers(32, size=(len(block), 2, 32))
        crossed = draw[:, 0, :, None] * 32 + draw[:, 1, None, :]
        hist = np.stack([np.bincount(row.ravel(), minlength=1024) for row in crossed])
        pooled = (hist @ cells.reshape(1024, -1)).reshape(-1, 2, 3, arms)
        block[:] = (pooled[..., :1] - pooled[..., 1:]) / size
    return {
        "target": target,
        "rate": totals / size,
        "bySeed": by_seed,
        "byLanguage": by_language,
        "delta": (totals[..., :1] - totals[..., 1:]) / size,
        "interval": np.percentile(samples, (2.5, 97.5), axis=0).transpose(1, 2, 3, 0),
    }
