import unittest

import rtm_repair_memodaydory_needletail as n


class TestNeedletail(unittest.TestCase):
    def test_total_can_hide_a_tie(self):
        stats = n.margins([4, 1, -1])
        self.assertEqual(stats["total"], 4)
        self.assertEqual(stats["leave_one_out"], [0, 3, 5])
        self.assertFalse(stats["passes"])
        self.assertTrue(n.margins([4, 2, -1])["passes"])

    def test_paired_law_weights_and_query_cost(self):
        rows = {
            name: [
                {"a": [int(name == "+++"), 0], "b": [int(name == "---"), 0]},
                {"a": [2, 2], "b": [2, 0]},
                {"a": [1, 1], "b": [0, 1]},
            ]
            for name in n.c.LABELS
        }
        result = n.comparison(rows, "a", "b")
        self.assertEqual(result["per_wiring"], [26 / 64, -2 / 32, 1])
        self.assertEqual(result["minimum"], 22 / 64)
        self.assertEqual(result["wins"], 2)

    def test_missing_condition_is_not_dropped(self):
        rows = {name: [{"a": [1, 0], "b": [0, 0]}] for name in n.c.LABELS}
        rows["---"] = []
        with self.assertRaises(ValueError):
            n.comparison(rows, "a", "b")
