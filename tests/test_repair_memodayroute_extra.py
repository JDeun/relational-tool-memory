"""Count real simulator queries and test the causal information boundary."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memodayroute_extra import collect, run_branch
from rtm_repair_memodayroute_post import _receipts
from test_repair_memodayecho_extra import _reference, _trial


class TestRoute(unittest.TestCase):
    def test_sql_counts(self):
        panel, plan, spec = _trial()
        fork, *_ = _reference(panel, plan["sku"], spec)
        plan = {**plan, "wrongPrevious": panel["previous"]}
        logs = []
        db = sqlite3.connect(":memory:")
        db.set_trace_callback(logs.append)
        with patch.object(sqlite3, "connect", return_value=db):
            result = collect(panel, plan, spec)
        n = len(fork)
        self.assertEqual(sum("JOIN current_account" in q for q in logs), 3 * n // 4)
        for branch in range(3):
            route = result["route"][branch]
            extra = result["extra"][branch]
            _receipts({**panel, **plan}, extra, route, fork, *spec[:3])
            np.testing.assert_array_equal(route >= 0, plan["selected"][0])
            for other in range(branch):
                shared = route == result["route"][other]
                np.testing.assert_array_equal(
                    extra[:, shared], result["extra"][other, :, shared].reshape(1, -1)
                )
        np.testing.assert_array_equal(result["trust"], result["wrongTrust"])

    def test_no_lookahead_or_sibling_effect(self):
        # In each group only the first of four streams is chosen.
        mask = np.tile(np.repeat([True, False, False, False], 8), 2)
        m = np.full(64, 0.3)
        old = np.zeros(64, dtype=int)

        def execute(branch, change):
            def read(row, chosen):
                return (row == change).astype(int)

            return run_branch(branch, mask, 8, m, old, read)[0]

        for branch in range(3):
            original = execute(branch, -1)
            altered = execute(branch, 2)
            np.testing.assert_array_equal(original[:3], altered[:3])
            np.testing.assert_array_equal(original[32:], altered[32:])
        np.testing.assert_array_equal(execute(2, -1)[:8], [0, 0, 0, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(execute(1, -1)[:8], np.arange(8) % 2)
        self.assertEqual(execute(0, -1)[0], 0)
        self.assertEqual(execute(0, -1)[1], 1)
        self.assertEqual(execute(0, 0)[1], 0)

    def test_duplicate_budget(self):
        mask = np.ones(8, dtype=bool)
        with self.assertRaises(ValueError):
            run_branch(0, mask, 2, np.ones(8), np.ones(8), self.fail)
