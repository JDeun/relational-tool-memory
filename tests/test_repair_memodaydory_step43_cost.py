"""Exhaustive row-retention checks on eight small, artificial token strings."""

import json
import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_step43_cost import analyze


def fixture():
    lines = (
        (1, 2, 3, 8),
        (1, 2, 3, 8),  # identical, including final position
        (1, 2, 3, 8),
        (1, 2, 3, 8, 9),  # prefix across lengths
        (1, 2, 6, 3, 8),
        (1, 2, 7, 3, 8),  # matching suffix after divergence
        (9,),
        (1, 2, 3, 8),  # private endpoint only and repeated unrelated row
    )
    ids = np.zeros((8, 7), np.int64)
    loc = np.zeros((8, 3), np.int64)
    for j, row in enumerate(lines):
        ids[j, : len(row)] = row
        loc[j, 0] = len(row) - 1
    return ids, loc


def ownership(ids, loc, mask):
    # Separate each private answer. Other projections are identified by their
    # entire causal token history and their original pair, even after compaction.
    positions = set()
    for row, last in enumerate(loc[:, 0]):
        if mask[row]:
            positions.add(("answer", row))
            for pos in range(last):
                positions.add((row // 2, tuple(ids[row, : pos + 1])))
    return len(positions)


class TestStep43Cost(unittest.TestCase):
    def test_all_nested_masks(self):
        ids, loc = fixture()
        masks = list(product((False, True), repeat=8))
        unique = {mask: ownership(ids, loc, mask) for mask in masks}
        arrays = {mask: np.array(mask) for mask in masks}
        # For each row: absent, drops at 43, continues, or continues reusing its endpoint.
        for levels in product(range(4), repeat=8):
            p = tuple(v >= 1 for v in levels)
            k = tuple(v >= 2 for v in levels)
            r = tuple(v == 3 for v in levels)
            remaining_work = unique[k] - sum(r)
            actual = analyze(ids, loc, arrays[p], arrays[k], arrays[r])
            self.assertEqual(
                actual,
                {
                    "before": unique[p],
                    "after": unique[k],
                    "projections": sum(p) + remaining_work,
                    "remaining": sum(k),
                    "rowsBefore": sum(p),
                    "reused": sum(r),
                    "dropped": sum(p) - sum(k),
                    "launches": int(any(p)) + int(remaining_work > 0),
                },
            )

    def test_orphans_and_empty_complement(self):
        ids, loc = fixture()
        all_rows = np.ones(8, bool)
        none = ~all_rows
        orphan = all_rows.copy()
        orphan[[0, 2, 4, 5, 6]] = False
        result = analyze(ids, loc, all_rows, orphan, orphan)
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(result["after"], 4 + 5 + 4)
        self.assertEqual(result["before"], 32 - 3 - 3 - 2)
        self.assertEqual(result["projections"], 18)
        self.assertEqual(result["launches"], 2)
        one = loc[:, 0] == 0
        self.assertEqual(analyze(ids, loc, one, one, one)["launches"], 1)
        self.assertEqual(analyze(ids, loc, one, one, none)["launches"], 2)
        self.assertEqual(analyze(ids, loc, all_rows, none, none)["launches"], 1)
        self.assertEqual(analyze(ids, loc, none, none, none)["launches"], 0)

    def test_reject_invalid_masks_locations_and_padding(self):
        ids, loc = fixture()
        p = np.ones(8, bool)
        empty = ~p
        bad = ids.copy()
        bad[0, -1] = 1
        for args in (
            (ids, loc, empty, p, empty),
            (ids, loc, p, empty, p),
            (ids, loc, p[:4], empty, empty),
            (ids, loc, p, p.astype(np.int8), empty),
            (ids, loc, p, p, p[:, None]),
            (ids.astype(float), loc, p, p, p),
            (ids, loc[:, :2], p, p, p),
            (ids, loc.astype(np.int32), p, p, p),
            (ids, loc - 1, p, p, p),
            (ids, loc + 7, p, p, p),
            (bad, loc, p, p, p),
        ):
            with self.assertRaises(ValueError):
                analyze(*args)
