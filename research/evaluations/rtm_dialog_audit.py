"""Independent integer upper bounds for one fixed first diagnostic input."""

from collections import Counter, defaultdict

import numpy as np


def _ids(values, ndim):
    a = np.asarray(values)
    if a.ndim != ndim or not a.size or a.dtype.kind not in "iu" or np.any(a < 0):
        raise ValueError("expected a nonempty array of nonnegative integer labels")
    return a


def _partition(indices, observations):
    buckets = defaultdict(list)
    for i in indices:
        buckets[observations[i]].append(i)
    return list(buckets.values())


def _leaf(indices, labels):
    # A decoder at this leaf can select only one value for each objective.
    return [max(Counter(values[i] for i in indices).values()) for values in labels]


def verify_row(first, second, targets):
    """Return no-query, first-only, fixed-second and adaptive-second counts.

    Rows of second are alternative continuations, not independent observations.
    The first answer is retained by both two-step decoders. Only the adaptive
    policy can select a different continuation in each first-answer bucket.
    Identity refers to the original row index even if two trajectories converge.
    """
    first = _ids(first, 1)
    second = _ids(second, 2)
    targets = _ids(targets, 2)
    n = len(first)
    if second.shape[1] != n or targets.shape != (n, 2):
        raise ValueError("expected shapes (N,), (M,N), (N,2)")

    metrics = ("first", "second", "both", "identity")
    indices = range(n)
    pairs = [tuple(row) for row in targets.tolist()]
    left, right = zip(*pairs, strict=True)
    labels = (left, right, pairs, indices)
    initial = _leaf(indices, labels)
    groups = _partition(indices, first.tolist())
    baseline = [_leaf(group, labels) for group in groups]
    single = [sum(column) for column in zip(*baseline, strict=True)]
    fixed = [0] * len(metrics)
    adaptive = [0] * len(metrics)
    per_group = [[0] * len(metrics) for _ in groups]
    for response in second.tolist():
        total = [0] * len(metrics)
        for group, best in zip(groups, per_group, strict=True):
            scores = [0] * len(metrics)
            for leaf in _partition(group, response):
                for j, count in enumerate(_leaf(leaf, labels)):
                    scores[j] += count
            for j, value in enumerate(scores):
                best[j] = max(best[j], value)
                total[j] += value
        fixed = [max(a, b) for a, b in zip(fixed, total, strict=True)]
    for best in per_group:
        for j, count in enumerate(best):
            adaptive[j] += count
    return {
        name: [initial[j], single[j], fixed[j], adaptive[j]]
        for j, name in enumerate(metrics)
    }
