"""Optimal fixed helper subset under a uniform prior on four helper bits."""

import math
import operator
from itertools import combinations


def _rows(table):
    rows = [tuple(map(float, row)) for row in table]
    if len(rows) != 16 or any(len(row) != 4 for row in rows):
        raise ValueError("expected 16 rows of four joint probabilities")
    for row in rows:
        if any(not math.isfinite(p) or not 0 <= p <= 1 for p in row):
            raise ValueError("probabilities must be finite and in [0, 1]")
        if abs(math.fsum(row) - 1.0) > 1e-6:
            raise ValueError("expected normalized probabilities")
    return rows


def make_plan(table, budget):
    """Maximize expected joint success before seeing any helper responses.

    Helper 0 is the most significant bit of the row number. Columns encode
    target pairs 00, 01, 10 and 11. Ties favor the first subset and pair.
    """
    if type(budget) is not int or not 0 <= budget <= 4:
        raise ValueError("budget must be an integer from 0 to 4")
    rows = _rows(table)
    plans = (_plan(rows, p) for p in combinations(range(4), budget))
    return max(plans, key=lambda plan: plan["expected"])


def fixed_plan(table, probes):
    """Hold an ordered list of observed helpers fixed while changing the table."""
    probes = list(probes)
    if any(type(i) is not int or i not in range(4) for i in probes):
        raise ValueError("expected helper indices from 0 to 3")
    if len(set(probes)) != len(probes):
        raise ValueError("helper indices must be distinct")
    return _plan(_rows(table), probes)


def _plan(rows, probes):
    groups = [[] for _ in range(1 << len(probes))]
    for index, row in enumerate(rows):
        key = 0
        for helper in probes:
            key = 2 * key + ((index >> (3 - helper)) & 1)
        groups[key].append(row)

    choices = []
    hits = []
    for group in groups:
        mass = [math.fsum(column) for column in zip(*group, strict=True)]
        winner = max(range(4), key=mass.__getitem__)
        choices.append([winner >> 1, winner & 1])
        hits.extend(row[winner] for row in group)
    # Sum once over all 16 rows to avoid subset-dependent rounding.
    expected = math.fsum(hits) / 16
    return {"probes": list(probes), "choices": choices, "expected": expected}


def act(plan, check) -> tuple[int, int]:
    """Read only the planned bits, in order, then select a target pair."""
    key = 0
    for helper in plan["probes"]:
        try:
            bit = operator.index(check(helper))
        except TypeError as exc:
            raise ValueError("expected an integer helper bit") from exc
        if bit not in (0, 1):
            raise ValueError("helper bit must be 0 or 1")
        key = 2 * key + bit
    a, b = plan["choices"][key]
    return a, b
