"""R8278. Evaluate audit routing with bilingual expression families kept together."""

import numpy as np


def _order(group, kind):
    for ids, width in ((group, 16), (kind, 8)):
        if (
            ids.shape != (128,)
            or ids.dtype.kind not in "iu"
            or not ((0 <= ids) & (ids < width)).all()
        ):
            raise ValueError("Invalid wording family or rule index")
    key = 8 * group.astype(np.int64) + kind.astype(np.int64)
    order = key.argsort()
    if not np.array_equal(key[order], np.arange(128)):
        raise ValueError("Every family must contain all eight rules exactly once")
    return order


def _lead(counts):
    best = counts[..., 2:].max(axis=(-2, -1))
    rivals = np.stack((counts[..., 1, 0], counts[..., 2, 0], best), axis=-1)
    return counts[..., 0, 0, None] - rivals


def metrics(actions, target, keep, group, kind):
    """Pair each English family with its Korean counterpart in every draw."""
    actions, target, keep, group, kind = map(
        np.asarray, (actions, target, keep, group, kind)
    )
    if actions.shape != (2, 2, 128, 8, 3, 26) or actions.dtype.kind != "b":
        raise ValueError("Expected binary decisions for both histories and models")
    if (
        target.shape != (128, 8)
        or target.dtype.kind not in "iu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Expected binary target integers")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(axis=-1) == 7).all()
    ):
        raise ValueError("Expected seven scored states per model and wording")
    order = _order(group, kind)
    correct = actions == target[None, None, :, :, None, None]
    wins = (correct | ~keep[None, :, :, :, None, None]).all(axis=3)
    counts = wins.sum(axis=2, dtype=np.int64)
    # Axes: memory, model, language, bilingual pair, rule, policy, reader.
    grid = wins[:, :, order].reshape(2, 2, 2, 8, 8, 3, 26)
    by_language = grid[..., 0].sum(axis=(3, 4), dtype=np.int64)
    by_kind = grid[..., 0].sum(axis=(2, 3), dtype=np.int64)
    balanced = by_language.sum(axis=0)
    both = (balanced[..., 0] > balanced[..., 1]).all(axis=1)

    clean, stale = grid.sum(axis=(2, 4), dtype=np.int64)
    draws = np.random.default_rng(827804).integers(8, size=(4096, 8))
    weights = np.zeros((4096, 8), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draws), 1)
    rate = np.empty((3, 2, 3, 26))
    delta = np.empty((3, 2, 3))
    interval = np.empty((3, 2, 3, 2))
    for i, tenths in enumerate((1, 5, 9)):
        # Pool both histories and languages before selecting a direct reader.
        pairs = (10 - tenths) * clean + tenths * stale
        totals = pairs.sum(axis=1)
        rate[i] = totals / 1280
        delta[i] = _lead(totals) / 1280
        sampled = (weights @ pairs.reshape(2, 8, -1)).reshape(2, 4096, 3, 26)
        bounds = np.quantile(_lead(sampled) / 1280, (0.025, 0.975), axis=1)
        interval[i] = bounds.transpose(1, 2, 0)
    passes = (delta >= [0.01, 0.01, 0.02]) & (interval[..., 0] > 0)
    useful = passes[..., :2].all(axis=-1)
    return {
        "counts": counts,
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "useful": useful,
        "internal": useful & passes[..., 2],
        "byLanguage": by_language,
        "byKind": by_kind,
        "bothLanguages": both,
    }
