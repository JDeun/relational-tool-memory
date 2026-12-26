"""Black-box repair and indistinguishability tests for the held operations."""

import unittest

from rtm_repair_bridge_tools import NAMES, run


class TestRepairBridgeTools(unittest.TestCase):
    def test_hidden_side_does_not_change_diagnostic(self):
        self.assertEqual(len(set(NAMES)), 3)
        receipts = []
        for pair, kind in enumerate(("ValueError", "KeyError", "TypeError")):
            first = run(pair, True, None)
            self.assertEqual(first, run(pair, False, None))
            ok, message = first
            self.assertFalse(ok)
            self.assertTrue(message.startswith(kind + ": "))
            self.assertTrue(message.split(": ", 1)[1])
            receipts.append(message)
        self.assertEqual(len(set(receipts)), 3)

    def test_each_intervention_is_local_and_repeatable(self):
        for pair in range(3):
            for first in (False, True):
                with self.subTest(pair=pair, first=first):
                    raw = run(pair, first, None)
                    self.assertEqual(run(pair, first, not first), raw)
                    self.assertEqual(run(pair, first, first), (True, ""))
                    self.assertEqual(run(pair, first, None), raw)

    def test_invalid_pair_does_not_alias_a_real_operation(self):
        for pair in (-1, 3):
            with self.assertRaises(ValueError):
                run(pair, False, None)
