"""PINE. Repair two joint-frequency cells per correction; keep original event IDs."""

import json
import sys
from functools import partial
from itertools import product
from pathlib import Path

SIZE = 8192
COLUMNS = (0, 3, 4, 5, 6, 7, 8, 9)


def cell(row):
    group = 4 * (row[0] > 0) + 2 * (row[1] > 0) + (row[2] > 0)
    column = 0
    for val in row[3:]:
        column = column * 2 + (val > 0)
    return group, column


class Ledger:
    """IDs 0 through n-1 address measured events. Other IDs reference them.

    Corrections are sign flips so their own inverse suffices for undo. Copies
    are permanent references to the original ID and add no measurements.
    """

    def __init__(self, rows):
        self.original = tuple(tuple(row) for row in rows)
        self.current = list(self.original)
        self.counts = [[0] * 128 for _ in range(8)]
        self.aliases = {}
        self.history = []
        self.future = []
        for row in self.original:
            if len(row) != 10 or any(x not in (-1, 1) for x in row):
                raise ValueError("expected R,X,Y and seven signs")
            group, c = cell(row)
            self.counts[group][c] += 1

    def _id(self, index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("integer ID required")
        if 0 <= index < len(self.current):
            return index
        if index in self.aliases:
            return self.aliases[index]
        raise IndexError("unknown original or copy ID")

    def copy(self, index):
        ref = self._id(index)
        uid = len(self.original) + len(self.aliases)
        self.aliases[uid] = ref
        return uid

    def resolve(self, index):
        return self.current[self._id(index)]

    def _apply(self, uid, column):
        before = self.current[uid]
        after = before[:column] + (-before[column],) + before[column + 1 :]
        i, j = cell(before)
        k, l = cell(after)
        if self.counts[i][j] <= 0 or (i, j) == (k, l):
            raise ArithmeticError("invalid source cell")
        self.counts[i][j] -= 1
        self.counts[k][l] += 1
        self.current[uid] = after

    def flip(self, index, column):
        if type(column) is not int or column not in COLUMNS:
            raise ValueError("only R or a raw response may change")
        edit = (self._id(index), column)
        self._apply(*edit)
        self.history.append(edit)
        self.future.clear()

    def undo(self):
        if not self.history:
            raise IndexError("no prior edit")
        edit = self.history.pop()
        self._apply(*edit)
        self.future.append(edit)

    def redo(self):
        if not self.future:
            raise IndexError("no pending edit")
        edit = self.future.pop()
        self._apply(*edit)
        self.history.append(edit)


# Independent indexing for an audit only. Lexicographic sign vectors give
# the full row-major ordering without using the incremental cell() function.
REFERENCE = {
    event: divmod(i, 128) for i, event in enumerate(product((-1, 1), repeat=10))
}


def rebuild(rows):
    counts = [[0] * 128 for _ in range(8)]
    for row in rows:
        i, j = REFERENCE[row]
        counts[i][j] += 1
    return counts


def snapshot(ledger):
    return (
        tuple(ledger.current),
        tuple(tuple(r) for r in ledger.counts),
        tuple(ledger.aliases.items()),
    )


def audit(seed, ledger, others):
    original = ledger.original
    if len(original) != SIZE or any(sum(v) != 1024 for v in ledger.counts):
        raise ValueError("expected 1024 events per R,X,Y triple")
    remote = [snapshot(other) for other in others]
    initial = rebuild(original)
    if initial != ledger.counts:
        raise ArithmeticError("initial counts")
    expected = list(original)
    frozen = tuple(id(r) for r in ledger.counts)
    checks = 0
    records = []
    # Eight distinct IDs in each 1024-event stratum. Vary the response port.
    for i in range(64):
        uid = 128 * i + 63
        col = 3 + i % 7
        alias = ledger.copy(uid)
        old = original[uid]
        response = tuple(-x if j == col else x for j, x in enumerate(old))
        both = (-response[0], *response[1:])
        if ledger.resolve(alias) != old or ledger.counts != initial:
            raise ArithmeticError("copy counted twice")
        # Undo and replay the entire pair, then return to the unedited state.
        sequence = (
            (partial(ledger.flip, alias, col), response),
            (partial(ledger.flip, uid, 0), both),
            (ledger.undo, response),
            (ledger.undo, old),
            (ledger.redo, response),
            (ledger.redo, both),
            (ledger.undo, response),
            (ledger.undo, old),
        )
        for action, truth in sequence:
            previous = ledger.resolve(uid)
            action()
            expected[uid] = truth
            if (
                ledger.current != expected
                or ledger.original != original
                or ledger.resolve(alias) != truth
                or ledger.resolve(uid) != truth
            ):
                raise ArithmeticError("event or copy mismatch")
            if tuple(id(r) for r in ledger.counts) != frozen:
                raise ArithmeticError("replaced count rows")
            if (
                ledger.counts != rebuild(expected)
                or REFERENCE[previous] == REFERENCE[truth]
            ):
                raise ArithmeticError("partial edit differs from reaggregation")
            if remote != [snapshot(other) for other in others]:
                raise ArithmeticError("unrelated device changed")
            checks += 1
        records.append(
            {
                "id": uid,
                "alias": alias,
                "column": col,
                "cells": [REFERENCE[z] for z in (old, response, both)],
            }
        )
    if ledger.counts != initial or any(
        ledger.resolve(k) != original[j] for k, j in ledger.aliases.items()
    ):
        raise ArithmeticError("restoration failure")
    return {
        "seed": seed,
        "events": len(original),
        "ids": len(records),
        "edits": 2 * len(records),
        "recounts": checks,
        "other_devices": len(others),
        "restored": True,
        "records": records,
    }


def run(batch):
    devices = [Ledger(item["rows"]) for item in batch]
    return [
        audit(item["seed"], devices[i], devices[:i] + devices[i + 1 :])
        for i, item in enumerate(batch)
    ]


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text())), sort_keys=True))
