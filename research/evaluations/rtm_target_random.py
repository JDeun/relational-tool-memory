"""Exact conditional randomization tail for two confidence-selection cohorts."""

from collections import Counter
from math import comb

import numpy as np


def _counts(deltas, k):
    """Multiplicity of each sum among k distinct situations in a cohort."""
    groups = Counter(deltas)
    remaining = len(deltas)
    counts = {0: Counter({0: 1})}
    for delta, n in groups.items():
        remaining -= n
        updated = {}
        for used, hist in counts.items():
            for take in range(max(0, k - used - remaining), min(n, k - used) + 1):
                out = updated.setdefault(used + take, Counter())
                ways = comb(n, take)
                for value, num in hist.items():
                    out[value + take * delta] += num * ways
        counts = updated
    return counts[k]


def exact(high, low, lowered):
    """Count assignments at or below observed cost, and all legal assignments."""
    high, low, lowered = map(np.asarray, (high, low, lowered))
    if (
        high.ndim != 2
        or high.shape[0] != 2
        or high.shape != low.shape
        or high.shape != lowered.shape
        or high.dtype.kind not in "iu"
        or low.dtype.kind not in "iu"
        or lowered.dtype.kind != "b"
    ):
        raise ValueError(
            "Expected two integer cost arrays and a boolean mask of shape (2, n)"
        )

    # All assignments share the same high-cost baseline. Convert before
    # subtraction so even unsigned costs and sums exceeding int64 remain exact.
    target = 0
    total = 1
    groups = []
    for a, b, mask in zip(high, low, lowered, strict=True):
        delta = [int(y) - int(x) for x, y in zip(a, b, strict=True)]
        k = int(mask.sum())
        target += sum(d for d, selected in zip(delta, mask, strict=True) if selected)
        groups.append(_counts(delta, k))
        total *= comb(len(delta), k)

    # As the first sum grows, the second cohort's admissible tail shrinks.
    left, right = groups
    available = sum(right.values())
    descending = sorted(right)
    hits = 0
    for value in sorted(left):
        while descending and value + descending[-1] > target:
            available -= right[descending.pop()]
        hits += available * left[value]
    return hits, total
