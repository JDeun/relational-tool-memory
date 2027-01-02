"""Independent majority counts for synthetic marker schedules."""

from itertools import combinations

import numpy as np


def _schedules():
    rows = []
    for left in combinations(range(4), 2):
        for right in combinations(range(4, 8), 2):
            marked = left + right
            for first in combinations(marked, 2):
                row = [0] * 8
                for i in marked:
                    row[i] = 1 if i in first else 2
                rows.append(row)
    return sorted(rows)


def _add(table, key, truth):
    counts = table.setdefault(key, [0, 0])
    counts[int(truth)] += 1


def _groups(row):
    answer, conflict, full_answer, full_conflict = {}, {}, {}, {}
    for i, marker in enumerate(row):
        changed, rest = divmod(i, 4)
        common, side = divmod(rest, 2)
        signals = (bool(marker) or changed == 0, bool(marker) or changed == 1)
        for q in (0, 1):
            differs = q == changed
            _add(conflict, (q, signals[q]), differs)
            _add(full_conflict, (q, marker, *signals), differs)
            for source in (0, 1):
                truth = source == side if differs else common
                _add(answer, (q, source, signals[q]), truth)
                _add(full_answer, (q, source, marker, *signals), truth)
    return answer, conflict, full_answer, full_conflict


def _pooled(a, b):
    # A single decision per observable key, with no schedule identifier.
    hits = 0
    for key in a.keys() | b.keys():
        u, v = a.get(key, (0, 0))
        x, y = b.get(key, (0, 0))
        hits += max(u + x, v + y)
    return hits


def _check_counts(rows, one, two):
    tables = [_groups(row) for row in rows]
    for i, a in enumerate(tables):
        singles = [sum(max(n) for n in t.values()) for t in a]
        if one[i].tolist() != singles:
            raise ValueError(f"Incorrect single-schedule counts at {i}")
        for j, b in enumerate(tables):
            pooled = [_pooled(u, v) for u, v in zip(a, b, strict=True)]
            if two[i, j].tolist() != pooled:
                raise ValueError(f"Incorrect pooled counts at ({i}, {j})")


def verify(schedules, one, two):
    """Check all single and ordered-pair counts in canonical schedule order."""
    for values, shape in (
        (schedules, (216, 8)),
        (one, (216, 4)),
        (two, (216, 216, 4)),
    ):
        if (
            not isinstance(values, np.ndarray)
            or values.dtype != np.int64
            or values.shape != shape
        ):
            raise ValueError(f"Expected int64 array of shape {shape}")
    rows = _schedules()
    if schedules.tolist() != rows:
        raise ValueError("Wrong marker assignments or noncanonical ordering")
    _check_counts(rows, one, two)
    return True
