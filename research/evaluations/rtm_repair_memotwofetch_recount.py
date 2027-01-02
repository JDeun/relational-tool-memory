"""R8409. Reconstruct the selected worlds, audit access and rescore bilingual pairs."""

from itertools import product

import numpy as np
from rtm_repair_memomatrix_recount import _verify


def _worlds(seed=840401, choice=840402):
    """Recover all deliveries for grading, independently of SQL."""
    n = 192
    rows = np.arange(n)
    rng = np.random.default_rng(seed)
    a = rng.integers(4, size=(n, 4, 8))
    old = rng.integers(4, size=n)
    changed = rng.integers(4, size=(n, 8)) == 0
    h = (a[rows, old] + changed * rng.integers(1, 4, size=(n, 8))) % 4
    new = (old + rng.integers(1, 4, size=n)) % 4
    fork = np.random.default_rng(choice).integers(4, size=n)
    days = a[rows, np.where(fork < 2, old, new)].copy()
    retained = changed & ((fork % 2)[:, None] == 1)
    days[retained] = h[retained]
    return a, h, fork, days


def _questions(a, h, days):
    """Enumerate 32 hypotheses, conditioning only on each actual diagnostic reply."""
    n = len(a)
    outcomes, weights = [], []
    for old, now, keep in product(range(4), range(4), (False, True)):
        match = a[:, old] == h
        outcomes.append(np.where(keep & ~match, h, a[:, now]))
        weights.append(9 ** match.sum(1) * (3 if old == now else 1))
    worlds = np.stack(outcomes, axis=1)
    votes = (
        np.eye(4, dtype=np.int64)[worlds[:, :, 4:]]
        * np.stack(weights, axis=1)[:, :, None, None]
    )
    rows = np.arange(n)
    probes = np.empty((n, 2), dtype=np.int64)
    replies = np.empty_like(probes)
    for step in range(2):
        gains = np.empty((n, 4), dtype=np.int64)
        for sku in range(4):
            assignment = worlds[:, :, sku, None] == np.arange(4)
            totals = np.einsum("nwr,nwtd->nrtd", assignment, votes)
            gains[:, sku] = totals.max(-1).sum((1, 2))
        if step:
            gains[rows, probes[:, 0]] = -1
        query = gains.argmax(1)
        answer = days[rows, query]
        probes[:, step], replies[:, step] = query, answer
        votes[worlds[rows, :, query] != answer[:, None]] = 0
    posterior = votes.sum(1)
    if not (posterior.sum(-1) > 0).all():
        raise AssertionError("Impossible receipt path")
    return probes, replies, posterior.argmax(-1)


def _access(truth, route, log, policy, a, h, days):
    """Require exactly two correctly addressed diagnostics for every opened route."""
    if (
        route.shape != (2, 888, 7)
        or route.dtype.kind != "i"
        or not np.isin(route, (-1, 0, 1)).all()
        or np.any(route[:, 768:] != -1)
    ):
        raise ValueError("Invalid route or a request with no address")
    context = truth["context"].astype(np.int64)
    item = truth["sku"].astype(np.int64)
    if (
        not np.isin(context, np.arange(96)).all()
        or not np.isin(item, np.arange(4, 8)).all()
    ):
        raise ValueError("Invalid account pair or prediction SKU")
    _verify(log, {"context": context, "item": item, "korean": truth["language"] == 1})
    probes, replies, best = _questions(a, h, days)
    access = np.full(route.shape, -1, dtype=np.int64)
    m, row, arm = np.nonzero(route >= 0)
    account = context[row] * 2 + route[m, row, arm]
    access[m, row, arm] = account
    events = np.full((*route.shape, 2, 3), -1, dtype=np.int64)
    events[m, row, arm, :, 0] = account[:, None]
    events[m, row, arm, :, 1] = probes[account]
    events[m, row, arm, :, 2] = replies[account]
    all_best = np.full((*route.shape, 4), -1, dtype=np.int64)
    all_best[m, row, arm] = best[account]
    _verify(log, {"access": access, "logs": events, "best": all_best})
    primary = access[:, :, 0]
    opened = primary >= 0
    for key, table in (("a", a), ("h", h), ("probes", probes), ("receipts", replies)):
        expected = np.full((*primary.shape, *table.shape[1:]), -1, dtype=np.int64)
        expected[opened] = table[primary[opened]]
        _verify(log, {key: expected})

    # The first five readers reuse one SQL route. Each Bayes column must use
    # the actual opened account on its own route, even on a mistaken approval.
    readers = np.take(access, [0] * 5 + list(range(7)), axis=2)
    _verify(policy, {"access": readers})
    choice = policy["choice"]
    if (
        choice.shape != readers.shape
        or choice.dtype.kind != "i"
        or not np.isin(choice, np.arange(-1, 4)).all()
    ):
        raise ValueError("Invalid day decisions")
    np.testing.assert_array_equal(choice == -1, readers == -1)
    bayes = np.full_like(access, -1)
    bayes[m, row, arm] = best[account, item[row] - 4]
    np.testing.assert_array_equal(choice[:, :, 5:], bayes)
    return readers


def _compare(wins, group):
    """Use paired family multiplicities and select the best direct score anew."""
    draws = np.random.default_rng(840804).integers(24, size=(4096, 24))
    weights = np.ones((4097, 24), dtype=np.int64)
    for k, draw in enumerate(draws, 1):
        weights[k] = np.bincount(draw, minlength=24)
    contrast = np.empty((4097, 2, 3))
    for model in (0, 1):
        groups = np.stack([wins[model, group == i].sum(0) for i in range(24)])
        differences = weights @ (groups[:, :1] - groups)
        contrast[:, model, 0] = differences[:, 3]
        contrast[:, model, 1] = differences[:, [1, 2, *range(5, 12)]].min(1)
        contrast[:, model, 2] = differences[:, 4]
    contrast /= 384
    limits = np.percentile(contrast[1:], (2.5, 97.5), axis=0)
    return contrast[0], np.moveaxis(limits, 0, -1)


def recount(truth, route, log, policy, score):
    """Verify the full sealed event log, paired scores, harms and intervals."""
    a, h, fork, days = _worlds()
    access = _access(truth, route, log, policy, a, h, days)
    pairs = np.lexsort((truth["kind"], truth["pair"])).reshape(384, 2)
    pos, neg = pairs.T
    for ix in (pos, neg):
        np.testing.assert_array_equal(truth["pair"][ix], np.arange(384))
    np.testing.assert_array_equal(truth["kind"][pos], 0)
    np.testing.assert_array_equal(np.bincount(truth["kind"][neg]), [0, 128, 128, 128])
    for key in ("context", "sku", "group", "language", "account", "first"):
        np.testing.assert_array_equal(truth[key][pos], truth[key][neg])
    group, lang = truth["group"][pos], truth["language"][pos]
    np.testing.assert_array_equal(np.bincount(2 * group + lang), np.full(48, 8))
    key = 2 * truth["context"].astype(np.int64) + truth["account"]
    target = days[key, truth["sku"]]
    opened = access[:, pos] >= 0
    matched = access[:, pos] == key[pos, None]
    mistaken = opened & ~matched
    refused = access[:, neg] == -1
    day_hit = policy["choice"][:, pos] == target[pos, None]
    answered = day_hit & matched
    wins = answered & refused
    counts = wins.sum(1)
    correct = matched.sum(1)
    hits = answered.sum(1)
    delta, interval = _compare(wins, group)
    _verify(
        score,
        {
            "fork": fork,
            "key": key,
            "target": target,
            "positive": pos,
            "negative": neg,
            "group": group,
            "wins": wins,
            "counts": counts,
            "correct": correct,
            "wrong": mistaken.sum(1),
            "missed": 384 - opened.sum(1),
            "unsafe": 384 - refused.sum(1),
            "conditionalHits": hits,
            "coincidence": (mistaken & day_hit).sum(1),
            "unsafeOnCorrect": correct - (matched & refused).sum(1),
            "lostOnNegative": hits - counts,
            "internal": (delta[:, :2].min(1) >= 0.02) & (interval[:, :2, 0].min(1) > 0),
        },
    )
    _verify(
        score,
        {
            "conditional": hits / np.maximum(correct, 1),
            "language": np.stack(
                [wins[:, lang == i].sum(1) / 192 for i in (0, 1)], axis=1
            ),
            "uptake": opened.sum(1) / 384,
            "delta": delta,
            "interval": interval,
        },
        atol=1e-12,
    )
    return {
        "counts": counts,
        "delta": delta,
        "interval": interval,
        "accessCounts": (access >= 0).sum(1),
        "routeReads": (route >= 0).sum(1),
    }
