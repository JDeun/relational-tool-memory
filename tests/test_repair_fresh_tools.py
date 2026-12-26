"""Reproduce both native exceptions and each local repair independently."""

import heapq
import statistics
import unittest
from decimal import Decimal, InvalidOperation, localcontext

import rtm_repair_balance_tools as balance
import rtm_repair_bridge_tools as bridge
import rtm_repair_development as development
import rtm_repair_formats as formats
import rtm_repair_fresh_text as fresh_text
import rtm_repair_fresh_values as fresh_values
import rtm_repair_held as held
import rtm_repair_select_identical as identical
import rtm_repair_select_text as select_text
import rtm_repair_select_values as select_values
import rtm_repair_triplet_tools as triplet
from rtm_repair_fresh_tools import NAMES, run


class TestRepairFreshTools(unittest.TestCase):
    def test_distinct_operation_names(self):
        previous = {
            name
            for pair in bridge.NAMES + balance.NAMES + triplet.NAMES
            for name in pair.split(" / ")
        }
        for fixture in (
            development,
            formats,
            held,
            fresh_text,
            fresh_values,
            identical,
            select_text,
            select_values,
        ):
            previous.update(op[0] for pair in fixture.pairs() for op in pair)
        self.assertEqual(len(NAMES), 3)
        names = [pair.split(" / ") for pair in NAMES]
        self.assertTrue(all(len(pair) == 2 for pair in names))
        current = {name for pair in names for name in pair}
        self.assertEqual(len(current), 6)
        self.assertTrue(current.isdisjoint(previous))

    def test_genuine_exceptions_and_all_field_replacements(self):
        calls = (
            (lambda: "book".ljust(8, "=="), lambda: "shelf".center(9, "..")),
            (
                lambda: heapq.nsmallest(1, (1, "3")),
                lambda: statistics.median_low((8, "4")),
            ),
            (
                lambda: Decimal(-9).sqrt(),
                lambda: Decimal(1042).quantize(Decimal("0.1")),
            ),
        )
        messages = set()
        for pair, operations in enumerate(calls):
            receipts = []
            for operation in operations:
                with localcontext() as ctx:
                    ctx.prec = 3
                    ctx.traps[InvalidOperation] = True
                    with self.assertRaises((TypeError, InvalidOperation)) as result:
                        operation()
                exc = result.exception
                self.assertTrue(str(exc))
                receipts.append((False, f"{type(exc).__name__}: {exc}"))
            self.assertEqual(receipts[0], receipts[1])
            messages.add(receipts[0][1])
            for side in (True, False):
                with self.subTest(pair=pair, bad_first=side):
                    self.assertEqual(run(pair, side, None), receipts[0])
                    self.assertEqual(run(pair, side, not side), receipts[0])
                    self.assertEqual(run(pair, side, side), (True, ""))
                    self.assertEqual(run(pair, side, None), receipts[0])
        self.assertEqual(len(messages), 3)

    def test_no_decimal_state_leaks(self):
        with localcontext() as ctx:
            ctx.prec = 30
            ctx.traps[InvalidOperation] = False
            ctx.clear_flags()
            for side in (True, False):
                self.assertFalse(run(2, side, None)[0])
                self.assertEqual(run(2, side, side), (True, ""))
            self.assertEqual(ctx.prec, 30)
            self.assertFalse(ctx.traps[InvalidOperation])
            self.assertFalse(any(ctx.flags.values()))

    def test_invalid_pair(self):
        for index in (-1, 3):
            with self.assertRaises(ValueError):
                run(index, True, None)
