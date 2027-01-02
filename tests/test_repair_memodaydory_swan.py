"""Hand-sized control records for SWAN."""

import unittest

import rtm_repair_memodaydory_swan as swan
import rtm_repair_memodaydory_wren as w


class SwanTests(unittest.TestCase):
    def setUp(self):
        self.rows = {4: [[1] * 12, [-1] * 12], 5: [[1] * 12]}
        self.models = {
            seed: w.fit({"seed": seed, "rows": rows})
            for seed, rows in self.rows.items()
        }
        self.archive = swan.Archive(self.rows, self.models)
        self.archive.link("a", 4, 0)
        self.archive.link("b", 4, 0)

    def test_shared_reading_without_new_control_events(self):
        archive = self.archive
        archive.link("a", 4, 0)
        self.assertEqual(archive.models, self.models)
        with self.assertRaises(ValueError):
            archive.link("a", 5, 0)
        archive.correct("a", "U", -1)
        self.assertEqual(archive.read_d("b"), -1)
        self.assertEqual(archive.rows[4][0][9], 1)
        self.assertEqual(archive.models[4]["sums"][15], [1, 1, 1, 1, -1, 1, 1, 1])
        self.assertEqual(archive.models[4]["counts"], self.models[4]["counts"])
        self.assertEqual(archive.models[5], self.models[5])
        archive.correct("b", "U", 1)
        self.assertEqual(archive.models, self.models)

    def test_switch_moves_all_eight_signs(self):
        self.archive.correct("b", "T", -1)
        model = self.archive.models[4]
        self.assertEqual(model["counts"][14:], [1, 0])
        self.assertEqual(model["sums"][14:], [[1] * 8, [0] * 8])
        self.assertEqual(self.archive.read_d("a"), 1)
        self.assertEqual(self.archive.models[5], self.models[5])

    def test_two_distinct_sources_and_undo(self):
        for field in ("U", "T"):
            self.assertEqual(
                swan.check_field(self.rows, self.models, 4, [1, 0], field),
                {"copy_ids": 4, "full_fit_checks": 6},
            )
