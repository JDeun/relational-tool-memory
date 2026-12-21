"""R7339. Opaque table tools with monotone demonstrations and independent probes."""

import operator
import re
from random import Random

import numpy as np

NAMES = (
    ("D78", "V31"),
    ("Q16", "H52"),
    ("F83", "R04"),
    ("N25", "C97"),
    ("A49", "K63"),
    ("G12", "Y08"),
    ("J90", "P45"),
    ("W27", "B81"),
)
_ORDER = (
    (0, 1, 2),
    (2, 1, 0),
    (2, 0, 1),
    (1, 2, 0),
    (1, 0, 2),
    (0, 2, 1),
    (1, 2, 0),
    (2, 0, 1),
)
_ROW = r"[1-9][0-9](?: [1-9][0-9]){2}"
_TABLE = re.compile(rf"{_ROW}\|{_ROW}\|{_ROW}")
BANK_SEED = 7339
PROBE_SEED = 7339039


def _reduce(g, side, line):
    a, b, c = line
    if g == 0:
        return c if side else a
    if g == 1:
        return sorted(line)[1] if side else min(line)
    if g == 2:
        return max(line) if side else sorted(line)[1]
    if g == 3:
        return (sum(line) + 1) // 3 if side else max(line) - min(line)
    if g == 4:
        return b if side else abs(a - c)
    if g == 5:
        return sum(line)
    # These four rules coincide with familiar reductions on increasing data.
    if g == 6:
        return max(b, c) if side else min(a, b)
    return a + max(a, b) + max(line) if side else abs(a - b) + abs(b - c)


def execute(g: int, side: int, x: str) -> str:
    """Evaluate one operation on any table of nine distinct two-digit numbers."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(8) or side not in (0, 1):
        raise ValueError("Unknown operation")
    if not isinstance(x, str) or not _TABLE.fullmatch(x):
        raise ValueError("Expected a 3 by 3 table with entries 10 to 99")
    rows = [list(map(int, row.split())) for row in x.split("|")]
    if len({v for row in rows for v in row}) != 9:
        raise ValueError("Expected nine distinct entries")
    columns = g in (1, 3, 7) or (g == 5 and side == 1)
    lines = zip(*rows, strict=True) if columns else rows
    values = [_reduce(g, side, line) for line in lines]
    return " ".join(f"{values[i]:03d}" for i in _ORDER[g])


def _ascending(lines):
    return all(a < b < c for a, b, c in lines)


def _draw(rng, axes):
    """Sample nine distinct values, optionally specifying the increasing axes."""
    while True:
        values = rng.sample(range(10, 100), 9)
        rows = [values[i : i + 3] for i in (0, 3, 6)]
        if axes is not None:
            row_up, col_up = axes
            # Sorting one axis preserves uniformity among layouts sorted on it.
            # Reject on the other axis so monotone tables have varied layouts.
            if row_up:
                rows = [sorted(row) for row in rows]
            elif col_up:
                rows = [sorted(col) for col in zip(*rows, strict=True)]
                rows = list(zip(*rows, strict=True))
            if (
                _ascending(rows) != row_up
                or _ascending(zip(*rows, strict=True)) != col_up
            ):
                continue
        return "|".join(" ".join(map(str, row)) for row in rows)


def bank() -> np.ndarray:
    """Keep unique literals without selecting for output order or balance."""
    rng = Random(BANK_SEED)
    seen = set()
    rows = []
    for g in range(8):
        cases = []
        for i in range(20):
            while True:
                x = _draw(rng, (i < 4, i < 4))
                fields = (x, execute(g, 0, x), execute(g, 1, x))
                keys = {s.replace(" ", "") for s in fields}
                if len(keys) == 3 and keys.isdisjoint(seen):
                    cases.append(x)
                    seen.update(keys)
                    break
        rows.append(cases)
    return np.asarray(rows, dtype=str)


def probes() -> np.ndarray:
    """Draw four layouts per slot before seeing any operation or reply."""
    rng = Random(PROBE_SEED)
    layouts = ((True, True), (True, False), (False, True), None)
    return np.asarray(
        [[_draw(rng, axes) for axes in layouts] for _ in range(16)], dtype=str
    )
