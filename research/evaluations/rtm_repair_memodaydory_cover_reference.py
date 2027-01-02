"""Exact worst-case tests required to distinguish unequal binary labels."""

from functools import cache
from itertools import combinations
from numbers import Integral


def _sequence(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return value
    raise ValueError("Expected a sequence")


def _matrix(value):
    rows = _sequence(value)
    if not 1 <= len(rows) <= 176:
        raise ValueError("Expected one to 176 rows")
    width = len(_sequence(rows[0]))
    if not width:
        raise ValueError("Expected a positive number of columns")
    result = []
    for row in rows:
        row = _sequence(row)
        if len(row) != width:
            raise ValueError("Expected a rectangular matrix")
        bits = []
        for bit in row:
            if hasattr(bit, "tolist"):
                bit = bit.tolist()
            if not isinstance(bit, Integral) or bit not in (0, 1):
                raise ValueError("Expected binary entries")
            bits.append(int(bit))
        result.append(tuple(bits))
    return result


def _fixed(probes, labels):
    """Try subsets by increasing cardinality, grouping identical transcripts."""
    width = len(probes[0])
    for size in range(width + 1):
        for subset in combinations(range(width), size):
            seen = {}
            for row, label in zip(probes, labels, strict=True):
                key = tuple(row[j] for j in subset)
                if seen.setdefault(key, label) != label:
                    break
            else:
                return subset
    return None


def depths(probes, labels):
    """Return minimum adaptive depth and fixed size, or (None, None).

    Only hypotheses with distinct output labels must be distinguished.
    All tests are deterministic and each binary observation costs one step.
    """
    x, y = _matrix(probes), _matrix(labels)
    width = len(x[0])
    if width > 10 or len(x) != len(y):
        raise ValueError("Expected up to ten probes and matching row counts")

    fixed = _fixed(x, y)
    if fixed is None:
        # The complete probe transcript already fails to distinguish two
        # labels. Any adaptive path also agrees on those two hypotheses.
        return None, None
    if not fixed:
        return 0, 0
    columns = tuple(
        frozenset(i for i, row in enumerate(x) if row[j]) for j in range(width)
    )
    distinct = len(set(y)) == len(y)

    def lower(group):
        # A depth-d subtree can output at most 2**d distinct labels.
        count = len(group) if distinct else len({y[i] for i in group})
        return (count - 1).bit_length()

    @cache
    def solve(group):
        floor = lower(group)
        if not floor:
            return 0
        # The fixed cover still separates all unequal labels here. Discard
        # its constant tests to obtain a feasible upper bound for this group.
        best = sum(bool(group & columns[j]) and not group <= columns[j] for j in fixed)
        if best == floor:
            return best

        # Ancestors' tests are constant on this group, so they cannot split
        # it again. The available actions depend only on its row indices.
        splits = []
        for column in columns:
            a = group & column
            if not a or a == group:
                continue
            b = group - a
            if len(b) > len(a):
                a, b = b, a
            if 1 + max(lower(a), lower(b)) < best:
                splits.append((a, b))
        for a, b in sorted(splits, key=lambda pair: len(pair[0])):
            first = solve(a)
            if 1 + first >= best:
                continue
            best = min(best, 1 + max(first, solve(b)))
            if best == floor:
                break
        return best

    return solve(frozenset(range(len(x)))), len(fixed)
