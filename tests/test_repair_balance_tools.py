"""Independent repair cohort checks for diagnostic leakage and state reuse."""

import unittest

import rtm_repair_bridge_tools as previous
from rtm_repair_balance_tools import NAMES, run


class TestRepairBalanceTools(unittest.TestCase):
    def test_operations_are_disjoint(self):
        names = {operation for pair in NAMES for operation in pair.split(" / ")}
        old = {operation for pair in previous.NAMES for operation in pair.split(" / ")}
        old.update(
            (
                "math.exp",
                "math.log1p",
                "datetime.date",
                "datetime.datetime",
                "statistics.mean",
                "statistics.median",
            )
        )
        self.assertEqual(len(NAMES), 3)
        self.assertEqual(len(names), 6)
        self.assertTrue(names.isdisjoint(old))

    def test_native_receipts_and_single_field_repairs(self):
        for pair, kind in enumerate((ValueError, IndexError, TypeError)):
            raw = run(pair, True, None)
            self.assertFalse(raw[0])
            self.assertTrue(raw[1].startswith(kind.__name__ + ": "))
            self.assertTrue(raw[1].split(": ", 1)[1])
            for side in (False, True):
                with self.subTest(pair=pair, bad_first=side):
                    self.assertEqual(run(pair, side, None), raw)
                    self.assertEqual(run(pair, side, not side), raw)
                    self.assertEqual(run(pair, side, side), (True, ""))
                    self.assertEqual(run(pair, side, None), raw)

    def test_repeated_repairs_do_not_consume_shared_queue_entries(self):
        for _ in range(5):
            self.assertEqual(run(1, False, False), (True, ""))
            self.assertEqual(run(1, True, True), (True, ""))

    def test_invalid_index(self):
        for pair in (-1, 3):
            with self.assertRaises(ValueError):
                run(pair, False, None)
