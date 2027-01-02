"""Held operation identities and complete two-field intervention checks."""

import calendar
import itertools
import unittest

import rtm_repair_balance_tools as balance
import rtm_repair_bridge_tools as bridge
from rtm_repair_triplet_tools import NAMES, run


class TestRepairTripletTools(unittest.TestCase):
    def test_disjoint_operation_names(self):
        old = {
            "math.exp",
            "math.log1p",
            "datetime.date",
            "datetime.datetime",
            "statistics.mean",
            "statistics.median",
        }
        for pair in bridge.NAMES + balance.NAMES:
            old.update(pair.split(" / "))
        current = {op for pair in NAMES for op in pair.split(" / ")}
        self.assertEqual(len(NAMES), 3)
        self.assertEqual(len(current), 6)
        self.assertTrue(current.isdisjoint(old))

    def test_visible_receipts_match_native_errors_on_both_sides(self):
        native = (
            (
                lambda: (51).to_bytes(2, "middle"),
                lambda: int.from_bytes(b"AB", "native"),
            ),
            (
                lambda: calendar.monthrange(2024, 13),
                lambda: calendar.monthcalendar(2025, 13),
            ),
            (lambda: itertools.groupby(None), lambda: enumerate(None)),
        )
        for pair, operations in enumerate(native):
            for first, operation in zip((True, False), operations, strict=True):
                with self.subTest(pair=pair, bad_first=first):
                    with self.assertRaises((TypeError, ValueError)) as result:
                        operation()
                    exc = result.exception
                    receipt = (False, f"{type(exc).__name__}: {exc}")
                    self.assertEqual(run(pair, True, None), receipt)
                    self.assertEqual(run(pair, False, None), receipt)
                    self.assertEqual(run(pair, first, not first), receipt)
                    self.assertEqual(run(pair, first, first), (True, ""))
                    self.assertEqual(run(pair, first, None), receipt)

    def test_invalid_pair_rejected(self):
        for index in (-1, 3):
            with self.assertRaises(ValueError):
                run(index, False, None)
