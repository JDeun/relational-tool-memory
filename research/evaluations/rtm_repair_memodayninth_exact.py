"""Independent ninth-probe verification by conditioning on complete replies.

Instead of recovering pairwise moments, refit the eight-bit posterior and
each of its possible nine-bit extensions directly. Integer prefix distances
suffice for the two ordered mechanisms. The shuffled mechanism draws from
a finite population without replacement.
"""

import numpy as np


def _counts(distance, width, errors):
    """Number of boundaries at a given distance, and positives at each rank."""
    # A falling boundary at t predicts one for ranks k < t. Its complement
    # has distance width - distance and predicts one at exactly k >= t.
    falling = distance == errors
    rising = distance == width - errors
    total = falling.sum(axis=1) + rising.sum(axis=1)
    # Start with all rising boundaries and exchange those at t > k for
    # falling boundaries using suffix counts. Column zero stands for t=1.
    delta = falling.astype(int) - rising
    positive = (
        rising.sum(axis=1, keepdims=True) + np.cumsum(delta[:, ::-1], axis=1)[:, ::-1]
    )
    return total, positive


def _draw(bits):
    """Mass of a specified ordered stream and its extension by a positive bit."""
    remaining = np.arange(33)[None, :]
    # Each interior count arises from two initial-bit/cut pairs.
    mass = np.full((len(bits), 33), 2.0 / 64)
    mass[:, [0, -1]] *= 0.5
    for step, reply in enumerate(bits.T):
        count = 32 - step
        matches = np.where(reply[:, None], remaining, count - remaining)
        mass *= np.maximum(matches, 0) / count
        remaining = remaining - reply[:, None]
    joint = (mass * remaining).sum(axis=1) / (32 - bits.shape[1])
    return mass.sum(axis=1), joint


def _belief(ranks, bits):
    width = bits.shape[1]
    free = 32 - width
    # Starting from all zero, moving a falling cut right costs one mismatch
    # on a sampled zero and removes one on a sampled one.
    steps = np.zeros((len(bits), 32), dtype=int)
    np.put_along_axis(steps, ranks, 1 - 2 * bits, axis=1)
    distance = bits.sum(axis=1, keepdims=True) + np.cumsum(steps, axis=1)
    good, positive = _counts(distance, width, 0)
    near, other = _counts(distance, width, 1)
    random_mass, random_joint = _draw(bits)
    likelihood = np.column_stack((good / 64, (free * good + near) / 2048, random_mass))
    # A one-error boundary must spend the exception on the mismatch. With
    # zero errors, free-1 choices preserve an unseen site's value and one
    # reverses it. Observed sites are fixed regardless of the mechanism.
    exception = (free - 1) * positive + (good[:, None] - positive) + other
    joint = positive / 64 + exception / 2048 + random_joint[:, None]
    posterior = joint / likelihood.sum(axis=1, keepdims=True)
    np.put_along_axis(posterior, ranks, bits, axis=1)
    return likelihood, posterior


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0, equal_nan=False)


def verify(table, plan):
    """Verify every unseen query and both branches, ignoring unused after rows."""
    ranks, bits = table["ranks"], table["bits"]
    if (
        ranks.shape != (256, 8)
        or bits.shape != (256, 8)
        or ranks.dtype.kind not in "iu"
        or bits.dtype.kind not in "iu"
        or np.any((ranks < 0) | (ranks >= 32))
        or not np.isin(bits, (0, 1)).all()
        or np.unique(bits, axis=0).shape[0] != 256
        or np.any(np.diff(np.sort(ranks, axis=1), axis=1) == 0)
    ):
        raise ValueError("Expected all 256 binary paths with eight distinct ranks")
    ranks, bits = ranks.astype(int), bits.astype(int)
    gain, after = plan["gain"], plan["after"]
    if (
        gain.shape != (256, 32)
        or after.shape != (256, 32, 2, 32)
        or gain.dtype != np.float64
        or after.dtype != np.float64
    ):
        raise ValueError("Invalid ninth-probe plan layout")
    like, before = _belief(ranks, bits)
    _close(table["likelihood"], like)
    _close(table["posterior"], before)
    _close(like.sum(axis=0), np.ones(3))
    seen = np.zeros_like(gain, dtype=bool)
    np.put_along_axis(seen, ranks, True, axis=1)
    np.testing.assert_array_equal(gain[seen], -1)
    row, query = np.nonzero(~seen)
    extended = np.column_stack((ranks[row], query))
    expected = np.zeros(len(row))
    for value in (0, 1):
        replies = np.column_stack((bits[row], np.full(len(row), value)))
        mass, updated = _belief(extended, replies)
        prob = mass.sum(axis=1) / like[row].sum(axis=1)
        p = before[row, query]
        _close(prob, p if value else 1 - p)
        _close(after[row, query, value], updated)
        expected += prob * np.minimum(updated, 1 - updated).sum(axis=1)

    risk = np.minimum(before, 1 - before).sum(axis=1)
    _close(gain[row, query], risk[row] - expected)
