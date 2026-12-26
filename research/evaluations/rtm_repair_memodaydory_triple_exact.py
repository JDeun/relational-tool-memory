"""Exact adaptive and fixed probe values for equally likely hypotheses."""

from functools import cache
from itertools import combinations
from numbers import Integral


def _sequence(x):
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, (tuple, list)):
        return x
    raise ValueError("Expected a rectangular sequence of binary rows")


def _ones(rows, n, *, probes):
    """Store the set of hypotheses with a positive answer in each column."""
    rows = _sequence(rows)
    if len(rows) != n:
        raise ValueError("Inconsistent number of hypotheses")
    width = len(_sequence(rows[0]))
    if (probes and width > 10) or (not probes and width == 0):
        raise ValueError("Expected up to ten probes and one or more targets")
    columns = [set() for _ in range(width)]
    for i, row in enumerate(rows):
        row = _sequence(row)
        if len(row) != width:
            raise ValueError("Ragged rows")
        for j, bit in enumerate(row):
            if hasattr(bit, "tolist"):
                bit = bit.tolist()
            if not isinstance(bit, Integral) or bit not in (0, 1):
                raise ValueError("Expected binary observations")
            if bit:
                columns[j].add(i)
    return tuple(frozenset(column) for column in columns)


def _add(left, right):
    return left[0] + right[0], left[1] + right[1], left[2] + right[2]


def values(probes, targets, budget):
    """Maximize (resolved endpoint bits, unique hypotheses, nonempty leaves).

    The budget counts tests on one root-to-leaf path. Identical probe rows
    remain distinct hypotheses, even when their targets also coincide.
    """
    if (
        isinstance(budget, bool)
        or not isinstance(budget, Integral)
        or not 0 <= budget <= 4
    ):
        raise ValueError("Budget must be an integer from zero to four")
    probes = _sequence(probes)
    n = len(probes)
    if not 1 <= n <= 11:
        raise ValueError("Expected one to eleven hypotheses")
    tests = _ones(probes, n, probes=True)
    goals = _ones(targets, n, probes=False)
    limit = min(int(budget), len(tests))
    hypotheses = frozenset(range(n))

    @cache
    def leaf(group):
        known = sum(group.isdisjoint(yes) or group <= yes for yes in goals)
        return len(group) * known, int(len(group) == 1), 1

    @cache
    def adaptive(group, remaining):
        best = leaf(group)
        if remaining and len(group) > 1:
            # An ancestor's probe is constant here. Every feasible split
            # therefore uses a new probe without tracking the path itself.
            for positive in tests:
                yes = group & positive
                if not yes or yes == group:
                    continue
                split = _add(
                    adaptive(yes, remaining - 1), adaptive(group - yes, remaining - 1)
                )
                best = max(best, split)
        return best

    # All fixed probes partition by a shared transcript regardless of path.
    fixed = leaf(hypotheses)
    for length in range(1, limit + 1):
        for subset in combinations(tests, length):
            groups = {}
            for i in hypotheses:
                transcript = tuple(i in positive for positive in subset)
                groups.setdefault(transcript, set()).add(i)
            score = (0, 0, 0)
            for group in groups.values():
                score = _add(score, leaf(frozenset(group)))
            fixed = max(fixed, score)
    return {"adaptive": adaptive(hypotheses, limit), "fixed": fixed}
