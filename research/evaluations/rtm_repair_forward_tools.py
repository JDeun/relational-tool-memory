"""R7369. Predict an opaque table tool's output in either of two possible worlds."""

import operator
from random import Random

import numpy as np
import rtm_repair_rulefresh_tools as fresh
import rtm_repair_ruleprobe_tools as tables

NAMES = ("M61", "A24", "U53", "Z96", "N83", "T41", "F02", "K18")
BANK_SEED = 7369
PROBE_SEED = 7369039


def _reduce(rule, world, line):
    a, b, c = line
    if rule == 0:
        return a if world else min(line)
    if rule == 1:
        return c if world else max(line)
    if rule == 2:
        return b if world else sorted(line)[1]
    return abs(a - c) if world else max(line) - min(line)


def execute(g: int, world: int, x: str) -> str:
    """The world changes the reduction, leaving the tool name, axis and order fixed."""
    g, world = operator.index(g), operator.index(world)
    if g not in range(8) or world not in (0, 1):
        raise ValueError("Unknown tool or world")
    if not isinstance(x, str) or not tables._TABLE.fullmatch(x):
        raise ValueError("Expected a 3 by 3 table with entries 10 to 99")
    rows = [tuple(map(int, row.split())) for row in x.split("|")]
    if len({v for row in rows for v in row}) != 9:
        raise ValueError("Expected nine distinct entries")
    lines = rows if g < 4 else zip(*rows, strict=True)
    values = [_reduce(g % 4, world, line) for line in lines]
    return " ".join(f"{values[i]:03d}" for i in fresh._ORDER[g][0])


def bank() -> np.ndarray:
    """Four shared anchors, four informative past inputs and sixteen requests."""
    rng = Random(BANK_SEED)
    seen = {
        key
        for panel in (tables, fresh)
        for array in (panel.bank(), panel.probes().reshape(8, 8))
        for g, row in enumerate(array)
        for x in row
        for key in fresh._keys(panel.execute, g, x)
    }
    rows = []
    for g in range(8):
        row = []
        while len(row) < 24:
            anchor = len(row) < 4
            x = tables._draw(rng, (anchor, anchor))
            keys = fresh._keys(execute, g, x)
            if len(keys) == (2 if anchor else 3) and keys.isdisjoint(seen):
                row.append(x)
                seen.update(keys)
        rows.append(row)
    return np.asarray(rows, dtype=str)


def probes() -> np.ndarray:
    """Four candidates per slot, sampled independently of both possible worlds."""
    rng = Random(PROBE_SEED)
    layouts = ((True, True), (True, False), (False, True), None)
    return np.asarray(
        [[tables._draw(rng, axes) for axes in layouts] for _ in range(16)], dtype=str
    )
