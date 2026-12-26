"""Hand-built DILL cases with repeated observations and unrelated devices."""

import json
import unittest
from copy import deepcopy

import rtm_repair_memodaydory_cumin as cumin
import rtm_repair_memodaydory_dill as dill


class DillTest(unittest.TestCase):
    def setUp(self):
        self.row = [-1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1, -1]
        self.device = {"seed": 7, "rows": [self.row.copy(), self.row.copy()]}

    def test_alias_only_changes_its_original(self):
        devices = {7: self.device}
        fits = {7: cumin.fit(self.device)}
        aliases = {97: (7, 1), 42: (7, 0)}
        dill.correct(devices, fits, aliases, 97, "L", 1)
        first, second = self.device["rows"]
        self.assertEqual(first, self.row)
        self.assertEqual(second, [-1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1])
        self.assertEqual(aliases, {97: (7, 1), 42: (7, 0)})
        self.assertEqual(fits[7], cumin.fit(self.device))
        self.assertEqual(sum(cell[0] for cell in fits[7]["stats"]), 2)

    def test_select_distinct_cells_before_duplicate_rows(self):
        other = self.row.copy()
        other[7] = -1
        rows = [*self.device["rows"], other]
        self.assertEqual(dill.select(rows, 2), [0, 2])
        self.assertEqual(dill.select(rows, 3), [0, 2, 1])

    def test_independent_correction_undo_redo(self):
        devices = [self.device, {"seed": 9, "rows": [self.row.copy()]}]
        fits = json.loads(json.dumps([cumin.fit(d) for d in reversed(devices)]))
        before = deepcopy((devices, fits))
        result = dill.report(devices, fits, n=1)
        self.assertEqual(result["alias_count"], 3)
        self.assertEqual(result["verified_transitions"], 12)
        for device in result["devices"]:
            for field in ("L", "U"):
                self.assertEqual(
                    device["checks"][field], {"correct": 1, "undo": 1, "redo": 1}
                )
        self.assertEqual((devices, fits), before)

    def test_reject_stale_model(self):
        fit = cumin.fit(self.device)
        fit["stats"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "Stale input fit"):
            dill.report([self.device], [fit], n=1)
