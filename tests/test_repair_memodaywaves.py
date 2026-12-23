"""Synthetic checks for eight observations in two adaptive waves."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memodaywaves_math as theory
import rtm_repair_memodaywaves_policy as policy
import rtm_repair_memodaywaves_score as score

eq = np.testing.assert_array_equal


class WavesTest(unittest.TestCase):
    # Each group's second site has the opposite past bit from its first.
    groups = np.arange(64).reshape(8, 8).T
    past = (np.arange(64) + np.arange(64) // 8) % 2

    def check_trace(self, k, change, second, expected):
        replies = self.past ^ change
        calls = []

        def query(sites):
            calls.append(list(sites))
            return replies[calls[-1]].tolist()

        decision, log = policy.inspect(self.past.copy(), self.groups.copy(), query, k)
        first = self.groups[:k, 0].tolist()
        self.assertEqual(calls, [first, second])
        sites = first + second
        self.assertEqual(len(set(sites)), 8)
        self.assertIn(np.asarray(log).dtype.kind, "iu")
        eq(log, np.column_stack([sites, replies[sites]]))
        eq(decision, expected)

    def test_quiet_first_wave_shares_even_the_last_change(self):
        for k in range(1, 8):
            for last in (0, 1):
                with self.subTest(k=k, last=last):
                    change = np.zeros(64, int)
                    change[self.groups[-1, 0]] = last
                    expected = np.zeros(64, int)
                    expected[self.groups[-1]] = last
                    self.check_trace(k, change, self.groups[k:, 0].tolist(), expected)

    def test_confirmation_shares_all_visited_groups(self):
        for k in range(1, 8):
            with self.subTest(k=k):
                change = np.zeros(64, int)
                change[self.groups[k - 1, :2]] = 1
                change[self.groups[6, 0]] = 1
                expected = np.zeros(64, int)
                expected[self.groups[[k - 1, 6]]] = 1
                second = [self.groups[k - 1, 1], *self.groups[k:7, 0]]
                self.check_trace(k, change, second, expected)
                # Unseen evidence cannot affect either the trace or the decisions.
                change[self.groups[-1]] = 1
                self.check_trace(k, change, second, expected)

    def test_first_conflict_retracts_sharing_everywhere(self):
        for k in range(1, 8):
            with self.subTest(k=k):
                change = np.ones(64, int)
                change[self.groups[0, 1]] = 0
                expected = np.zeros(64, int)
                expected[self.groups[:7, 0]] = 1
                self.check_trace(
                    k, change, [self.groups[0, 1], *self.groups[k:7, 0]], expected
                )

    def test_exact_expected_errors(self):
        enumerated = score.integrate()
        closed = theory.risks()
        for table in (enumerated, closed):
            self.assertEqual(table.shape, (3, 2, 7))
            self.assertTrue(all(isinstance(x, Fraction) for x in table.flat))
        eq(enumerated, closed)
        self.assertEqual(closed[0, 0, 0], Fraction(1, 2))
        self.assertEqual(closed[0, 1, 0], Fraction(1223, 64))

    def test_waits_at_each_concurrency_limit(self):
        waits = theory.rounds()
        self.assertIn(waits.dtype.kind, "iu")
        eq(
            waits,
            [
                [8] * 7,
                [5, 4, 5, 4, 5, 4, 5],
                [3, 3, 3, 2, 3, 3, 3],
                [2] * 7,
                [2] * 7,
            ],
        )
