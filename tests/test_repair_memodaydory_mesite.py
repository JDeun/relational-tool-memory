"""Small checks of channel signs and exact response-table coding."""

import unittest

import rtm_repair_memodaydory_mesite as m


class TestMesite(unittest.TestCase):
    def test_signal_order(self):
        self.assertEqual(m.signals((1, -1, -1, 1)), (1, -1, -1, -1, -1, 1, -1, 1, 0, 0))
        self.assertEqual(m.signals((1, -1, 1, -1)), (1, -1, 1, 1, 1, -1, 0, 0, 1, -1))
        self.assertEqual(m.signals((1, 1, -1, 0))[5:], (0,) * 5)

    def test_class_index(self):
        table = {"a": "001", "b": "001", "c": "101", "d": "100"}
        full = m.classify(table, (0, 1, 2))
        self.assertEqual((full["count"], full["bits"]), (3, 2))
        self.assertEqual(m.classify(table, (1,))["bits"], 0)
        self.assertEqual(
            m.separating(full["classes"]), [["a", "d", 0], ["a", "c", 0], ["d", "c", 2]]
        )

    def test_one_field(self):
        records = ((-1,) * 6, (-1,) * 5 + (1,))
        table = {"a": "00", "b": "01", "c": "11"}
        ex = m.one_change(table, records)
        self.assertEqual(set(ex), {"J"})
        self.assertEqual(ex["J"]["revised"], ["0", "1"])
        self.assertEqual(m.conditional(table, records, (5,))["bits"], 2)
