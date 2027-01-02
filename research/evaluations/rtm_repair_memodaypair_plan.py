"""R8383. Greedy public two-probe plan with shared exception retention."""

import numpy as np


def _votes(response, targets, weight, branches):
    """Accumulate integer posterior mass by reply path, target SKU and day."""
    n = len(response)
    counts = np.zeros((n, branches, 4, 4), dtype=np.int64)
    index = (
        np.arange(n)[:, None, None],
        response[:, :, None],
        np.arange(4),
        targets,
    )
    np.add.at(counts, index, weight[:, :, None])
    return counts


def _normalize(counts, parent):
    """Keep the parent forecast on branches of zero probability."""
    total = counts.sum(-1, keepdims=True)
    result = np.broadcast_to(parent[..., None, :, :], counts.shape).copy()
    return np.divide(counts, total, out=result, where=total > 0)


def _batch(a, h):
    n = len(a)
    old, current, keep = np.indices((4, 4, 2)).reshape(3, 32)
    exception = a != h[:, None]
    # Relative history likelihood per item: 3/4 versus 1/12. The factor
    # for keeping the same supplier is (1/2)/(1/6) relative to any other.
    likelihood = np.where(exception, 1, 9).prod(-1, dtype=np.int64)
    weight = likelihood[:, old] * np.where(old == current, 3, 1)
    values = np.where(
        exception[:, old] & (keep == 1)[None, :, None], h[:, None], a[:, current]
    )
    targets = values[:, :, 4:]

    # The denominator of expected accuracy is independent of the question.
    # Keep all scores integral so argmax ties always favor the lowest SKU.
    gains = np.empty((n, 4), dtype=np.int64)
    for item in range(4):
        counts = _votes(values[:, :, item], targets, weight, 4)
        gains[:, item] = counts.max(-1).sum((1, 2))
    first = gains.argmax(1)
    response = values[np.arange(n), :, first].astype(np.int64)
    second = np.empty((n, 4), dtype=np.int64)
    best = np.full((n, 4), -1, dtype=np.int64)
    leaves = np.empty((n, 4, 4, 4, 4), dtype=np.int64)
    for item in range(4):
        path = 4 * response + values[:, :, item]
        votes = _votes(path, targets, weight, 16).reshape(n, 4, 4, 4, 4)
        gain = votes.max(-1).sum((2, 3))
        improve = (first[:, None] != item) & (gain > best)
        second[improve] = item
        best[improve] = gain[improve]
        leaves[improve] = votes[improve]

    parents = leaves.sum(2)
    total = weight.sum(1)
    prior = parents.sum(1) / total[:, None, None]
    one = _normalize(parents, prior)
    two = _normalize(leaves, one)
    oracle = np.concatenate((prior[:, None], one, two.reshape(n, 16, 4, 4)), axis=1)
    mass = leaves[..., 0, :].sum(-1) / total[:, None, None]
    return first, second, oracle, mass


def plan(a, h):
    """Choose SKUs 0..3 for prediction on 4..7 using public profiles only.

    Oracle order: prior, first receipt r at 1+r, second receipt s at 5+4r+s.
    Mass is the joint receipt distribution for the selected question tree.
    """
    a, h = np.asarray(a), np.asarray(h)
    if (
        a.ndim != 3
        or a.shape[1:] != (4, 8)
        or h.shape != (len(a), 8)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any() for x in (a, h)
        )
    ):
        raise ValueError("Expected four supplier profiles and one eight-item history")
    n = len(a)
    first = np.empty(n, dtype=np.int64)
    second = np.empty((n, 4), dtype=np.int64)
    oracle = np.empty((n, 21, 4, 4), dtype=np.float64)
    mass = np.empty((n, 4, 4), dtype=np.float64)
    for start in range(0, n, 1024):
        rows = slice(start, start + 1024)
        first[rows], second[rows], oracle[rows], mass[rows] = _batch(
            a[rows].astype(np.int64, copy=False), h[rows].astype(np.int64, copy=False)
        )
    return {"first": first, "second": second, "oracle": oracle, "mass": mass}
