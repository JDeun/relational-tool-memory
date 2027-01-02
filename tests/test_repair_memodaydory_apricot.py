import unittest
from unittest.mock import Mock, patch

import rtm_repair_memodaydory_apricot as apricot
import rtm_repair_memodaydory_juniper as juniper


class ApricotTest(unittest.TestCase):
    def test_signed_edits_are_independent_and_in_row_order(self):
        x, y, z = (1, -1, 1, 1), (-1, 1, 1, -1), (1, 1, -1, 1)
        rows = [(*x, 1), (*y, -1), (*z, 1)]
        controls = [(*y, -1), (*x, 1)]
        leaf = juniper.replay(rows, controls)
        tree = {"a": y, "children": [{"a": x, "children": [None, leaf]}, None]}
        rng = Mock()
        rng.randrange.side_effect = [31, 0]
        with patch.object(juniper.chestnut, "tree", return_value=tree) as plan:
            record = apricot.freeze(3, rows, (1, 0, 1), rng)
        plan.assert_called_once_with(juniper.soft(rows), "soft")
        self.assertEqual(rng.randrange.call_count, 2)
        self.assertEqual(record["controls"], controls)
        self.assertEqual(record["rows"], [(*x, 1), (*y, -1), (*z, 1)])
        self.assertEqual(record["original"], leaf)
        self.assertEqual(
            record["edits"],
            [
                juniper.replay([(*x, -1), (*y, -1), (*z, 1)], controls),
                juniper.replay([(*x, 1), (*y, 1), (*z, 1)], controls),
                juniper.replay([(*x, 1), (*y, -1), (*z, -1)], controls),
            ],
        )

    def test_first_edit_reused_without_another_calibration_or_replay(self):
        rows = [(1, 1, 1, -1, -1)]
        controls = [(1, -1, 1, -1, 1), (1, -1, 1, 1, -1)]
        baseline = {
            "id": 5,
            "rows": rows,
            "controls": controls,
            "original": juniper.replay(rows, controls),
            "corrected": juniper.replay([(1, 1, 1, -1, 1)], controls),
        }
        expected = baseline["corrected"]
        with (
            patch.object(juniper, "freeze", return_value=baseline),
            patch.object(juniper, "replay") as replay,
        ):
            record = apricot.freeze(5, rows, (0, 0, 0), Mock())
        replay.assert_not_called()
        self.assertEqual(set(record), {"id", "rows", "controls", "original", "edits"})
        self.assertEqual(record["edits"], [expected])
        self.assertEqual(set(record["edits"][0]), {"w", "m", "policy"})
