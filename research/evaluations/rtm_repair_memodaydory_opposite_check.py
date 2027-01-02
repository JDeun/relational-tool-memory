"""Exact, independent audit of forward and reversed two-source score changes."""

from fractions import Fraction
from itertools import permutations

import numpy as np


def _components(base, forward, reverse):
    odd, even = [], []
    for b, f, r in zip(base, forward, reverse, strict=True):
        plus, minus = f - b, r - b
        odd.append((plus - minus) / 2)
        even.append((plus + minus) / 2)
    return tuple(v for a, b in (odd, even) for v in ((a - b) / 2, (a + b) / 2))


def _vote(base, components, mask):
    a, b = base
    for k, value in enumerate(components):
        if mask & (1 << k):
            a += value
            b += value if k % 2 else -value
    return a > 0, b > 0


def _reachable(base, target):
    # Mixed signs can be attained with a sufficiently large shift. For equal
    # signs split the conserved sum in half. A tie counts as two negatives.
    left, right = (v > 0 for v in target)
    return left != right or left == (sum(base) > 0)


def _contributions(votes, answers):
    totals = [[0, 0] for _ in range(4)]
    for order in permutations(range(4)):
        mask = 0
        for k in order:
            after = mask | (1 << k)
            for source, answer in enumerate(answers):
                before_hit = votes[mask][source] == answer
                after_hit = votes[after][source] == answer
                totals[k][source] += int(after_hit) - int(before_hit)
            mask = after
    return totals


def verify(scores, parts, votes, reachable, yes, units):
    """Verify rounded components, exact signs and 24-permutation hit changes."""
    if type(scores) is not np.ndarray or scores.ndim != 3 or not len(scores):
        raise ValueError("Expected nonempty score triples")
    n = len(scores)
    for array, shape, dtype, name in (
        (scores, (n, 3, 2), np.float32, "scores"),
        (parts, (n, 4), np.float64, "parts"),
        (votes, (n, 16, 2), np.bool_, "votes"),
        (reachable, (n, 2), np.bool_, "reachable"),
        (yes, (n, 2), np.bool_, "yes"),
        (units, (n, 4, 2), np.int64, "units"),
    ):
        if (
            type(array) is not np.ndarray
            or array.dtype != dtype
            or array.shape != shape
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Invalid {name}")
    for i, row in enumerate(scores.tolist()):
        base, forward, reverse = (tuple(map(Fraction, pair)) for pair in row)
        components = _components(base, forward, reverse)
        rounded = np.array(list(map(float, components)), dtype=np.float64)
        if not np.array_equal(rounded.view(np.uint64), parts[i].view(np.uint64)):
            raise ValueError(f"Incorrect parts for pair {i}")
        # Exact signed differences can survive cancellation even if they
        # disappear from the exported double-precision components.
        expected = [_vote(base, components, mask) for mask in range(16)]
        if not np.array_equal(votes[i], expected):
            raise ValueError(f"Incorrect votes for pair {i}")
        possible = [_reachable(base, target) for target in (forward, reverse)]
        if not np.array_equal(reachable[i], possible):
            raise ValueError(f"Incorrect reachability for pair {i}")
        if not np.array_equal(units[i], _contributions(expected, yes[i].tolist())):
            raise ValueError(f"Incorrect units for pair {i}")
    return True
