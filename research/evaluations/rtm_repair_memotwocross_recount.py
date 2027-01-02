"""R8433. Recount account, delivery and refusal outcomes across four worlds."""

import numpy as np
from rtm_repair_memotwoacct_verify import _same
from rtm_repair_memotwofetch_recount import _worlds


def _pairs(truth):
    """Put the affirmative request first in each of the 384 shuffled pairs."""
    for field, limit in (
        ("pair", 384),
        ("group", 24),
        ("account", 2),
        ("first", 2),
        ("language", 2),
        ("kind", 4),
        ("sku", 8),
        ("context", 96),
    ):
        x = truth[field]
        if (
            x.shape != (768,)
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x >= limit).any()
        ):
            raise ValueError(f"Invalid {field} labels")
    if (truth["sku"] < 4).any():
        raise ValueError("Diagnostic SKU used as target")
    ix = np.lexsort((truth["kind"], truth["pair"])).reshape(384, 2)
    pos, neg = ix.T
    for rows in (pos, neg):
        np.testing.assert_array_equal(truth["pair"][rows], np.arange(384))
    for field in ("group", "account", "first", "language", "context", "sku"):
        np.testing.assert_array_equal(truth[field][pos], truth[field][neg])
    np.testing.assert_array_equal(truth["kind"][pos], 0)
    np.testing.assert_array_equal(np.bincount(truth["kind"][neg]), [0, 128, 128, 128])
    group = truth["group"][pos].astype(np.int64)
    cells = 2 * group + truth["language"][pos].astype(np.int64)
    np.testing.assert_array_equal(np.bincount(cells), np.full(48, 8))
    return pos, neg, group


def _compare(wins, group):
    """Resample bilingual families once and carry all four histories together."""
    draws = np.random.default_rng(843204).integers(24, size=(4096, 24))
    weights = np.ones((4097, 24), dtype=np.int64)
    for i, draw in enumerate(draws, 1):
        weights[i] = np.bincount(draw, minlength=24)
    gap = np.empty((2, 4097, 6))
    for model in range(2):
        # Compute within-family count differences before weighting. Taking
        # their minimum after weighting reselects the best comparator per draw.
        grouped = np.zeros((24, 3, 7), dtype=np.int64)
        for i in range(24):
            grouped[i] = wins[model][:, group == i].sum(axis=(0, 1))
        difference = grouped[:, 2:3, :1] - grouped
        sampled = (weights @ difference.reshape(24, 21)).reshape(-1, 3, 7)
        alternatives = np.take(sampled, [1, 2, 5, 6], axis=2)
        gap[model] = np.column_stack(
            (
                sampled[:, 2, 3],
                sampled[:, 2, 5],
                alternatives[:, 2].min(axis=1),
                alternatives.min(axis=(1, 2)),
                sampled[:, 1, 0],
                sampled[:, 0, 0],
            )
        )
    gap /= 4 * 384
    bounds = np.quantile(gap[:, 1:], (0.025, 0.975), axis=1)
    return gap[:, 0], np.moveaxis(bounds, 0, -1)


def recount(truth, policy, score):
    """Check all score fields independently of SQL execution and route generation."""
    pos, neg, group = _pairs(truth)
    key = 2 * truth["context"].astype(np.int64) + truth["account"].astype(np.int64)
    target = np.empty((4, 768), dtype=np.int64)
    for world in range(4):
        days = _worlds(842801 + world, 842811 + world)[3]
        target[world] = days[key, truth["sku"]]

    access, choice = policy["access"], policy["choice"]
    for x, shape, limit in (
        (access, (2, 4, 888, 3), 192),
        (choice, (2, 4, 888, 3, 7), 4),
    ):
        if (
            x.shape != shape
            or x.dtype.kind != "i"
            or (x < -1).any()
            or (x >= limit).any()
        ):
            raise ValueError("Invalid physical account or delivery decision")
    if (access[:, :, 768:] != -1).any() or np.any(
        (access[..., None] < 0) != (choice < 0)
    ):
        raise AssertionError("Access on an ordinary prompt or inconsistent abstention")

    positive = access[:, :, pos]
    right = positive == key[pos, None]
    denied = access[:, :, neg] < 0
    day = choice[:, :, pos] == target[None, :, pos, None, None]
    wins = day & (right & denied)[..., None]
    by_world = wins.sum(axis=2)
    counts = by_world.sum(axis=1)
    correct = right.sum(axis=(1, 2))
    missed = (positive < 0).sum(axis=(1, 2))
    wrong = 1536 - correct - missed
    unsafe = 1536 - denied.sum(axis=(1, 2))

    # A refusal mistake invalidates a paired win, but does not change which
    # reader predicts the right day given an already correct account.
    outcome = 2 * (~day[..., 0]).astype(int) + (~day[..., 5])
    unique = np.stack(
        [(right & (outcome == code)).sum(axis=(1, 2)) for code in range(4)], axis=-1
    )
    np.testing.assert_array_equal(unique.sum(axis=-1), correct)
    delta, interval = _compare(wins, group)
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    _same(
        score,
        {
            "key": key,
            "target": target,
            "positive": pos,
            "negative": neg,
            "group": group,
            "wins": wins,
            "counts": counts,
            "byWorld": by_world,
            "correct": correct,
            "wrong": wrong,
            "missed": missed,
            "unsafe": unsafe,
            "unique": unique,
            "delta": delta,
            "interval": interval,
            "internal": passed[:, :4].all(axis=1),
            "routing": passed[:, 4:].all(axis=1),
        },
    )
    return {"counts": counts, "interval": interval, "unique": unique}
