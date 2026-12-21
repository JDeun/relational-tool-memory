"""R7354. Fresh table operations, with a balanced side assignment independent of data."""

import operator
from random import Random

import numpy as np
import rtm_repair_ruleprobe_tools as prior

NAMES = (
    ("S48", "K27"),
    ("N09", "V64"),
    ("E19", "U82"),
    ("B34", "F96"),
    ("X81", "Y62"),
    ("H55", "L03"),
    ("P37", "J69"),
    ("T28", "C04"),
)
BANK_SEED = 7354
PROBE_SEED = 7354039
SWAP_SEED = 7354040
_SWAPPED = frozenset(Random(SWAP_SEED).sample(range(8), 4))

# Output order and axis travel with the reducer when its name is exchanged.
_ORDER = (
    ((1, 2, 0), (2, 0, 1)),
    ((1, 0, 2), (0, 2, 1)),
    ((0, 1, 2), (2, 1, 0)),
    ((1, 0, 2), (2, 0, 1)),
    ((0, 2, 1), (2, 1, 0)),
    ((2, 0, 1), (1, 2, 0)),
    ((2, 1, 0), (0, 1, 2)),
    ((1, 0, 2), (1, 2, 0)),
)
_COLUMNS = (
    (False, True),
    (True, False),
    (False, False),
    (True, False),
    (True, False),
    (True, True),
    (False, True),
    (False, True),
)


def _reduce(g, rule, line):
    a, b, c = line
    if g == 0:
        return c if rule else min(line)
    if g == 1:
        return (sum(line) + 1) // 3 if rule else b
    if g == 2:
        return sorted(line)[1]
    if g == 3:
        return max(line) - min(line) if rule else sum(line)
    if g == 4:
        return c if rule else abs(a - c)
    if g == 5:
        return a if rule else max(line)
    # On increasing triples these reduce to the middle entry, range or mean.
    if g == 6:
        return max(a, min(b, c)) if rule else min(max(a, b), c)
    if rule:
        return (a + sorted(line)[1] + c + 1) // 3
    return max(0, b - a, c - b, c - a)


def execute(g: int, side: int, x: str) -> str:
    """Run one named operation on an arbitrary valid table."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(8) or side not in (0, 1):
        raise ValueError("Unknown operation")
    if not isinstance(x, str) or not prior._TABLE.fullmatch(x):
        raise ValueError("Expected a 3 by 3 table with entries 10 to 99")
    rows = [tuple(map(int, row.split())) for row in x.split("|")]
    if len({n for row in rows for n in row}) != 9:
        raise ValueError("Expected nine distinct entries")
    rule = side ^ (g in _SWAPPED)
    lines = zip(*rows, strict=True) if _COLUMNS[g][rule] else rows
    values = [_reduce(g, rule, line) for line in lines]
    return " ".join(f"{values[i]:03d}" for i in _ORDER[g][rule])


def _keys(run, g, text):
    # Inputs and outputs contain only ASCII digits, bars and single spaces.
    return {s.replace(" ", "") for s in (text, run(g, 0, text), run(g, 1, text))}


def bank() -> np.ndarray:
    """Draw four monotone demonstrations and sixteen unsorted requests per group."""
    rng = Random(BANK_SEED)
    rows = []
    seen = {
        key
        for g, examples in enumerate(prior.bank())
        for text in examples
        for key in _keys(prior.execute, g, text)
    }
    for g in range(8):
        row = []
        while len(row) < 20:
            history = len(row) < 4
            x = prior._draw(rng, (history, history))
            keys = _keys(execute, g, x)
            if len(keys) == 3 and keys.isdisjoint(seen):
                row.append(x)
                seen.update(keys)
        rows.append(row)
    return np.asarray(rows, dtype=str)


def probes() -> np.ndarray:
    """Generate each slot's four alternatives without looking at operations or outputs."""
    rng = Random(PROBE_SEED)
    layouts = ((True, True), (True, False), (False, True), None)
    return np.asarray(
        [[prior._draw(rng, axes) for axes in layouts] for _ in range(16)], dtype=str
    )
