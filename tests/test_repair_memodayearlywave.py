"""Exhaustive synthetic response paths for the four-site concurrency limit."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_memodayearlywave_policy as data
import rtm_repair_memodaywaves_policy as previous

eq = np.testing.assert_array_equal


class EarlyWaveTest(unittest.TestCase):
    # Within each group the second site precedes the next group's first
    # site numerically. Its past action is opposite to the first site's.
    groups = np.arange(64).reshape(4, 8, 2).transpose(1, 0, 2).reshape(8, 8)
    past = (np.arange(64) + np.arange(64) // 2) % 2

    def check_path(self, bits, hidden):
        changed = [i for i, value in enumerate(bits[:7]) if value]
        early = any(bits[:4])
        final = self.groups[changed[0], 1] if changed else self.groups[7, 0]
        sites = [*self.groups[:7, 0], final]
        plan = [sites[:4], sites[4:]] if early else [sites[:4], sites[4:7], [final]]
        replies = self.past ^ hidden
        replies[sites] = self.past[sites] ^ bits
        calls = []

        def query(batch):
            calls.append(list(batch))
            return replies[calls[-1]].tolist()

        decision, log, rounds = data.inspect(
            self.past.copy(), self.groups.copy(), query
        )
        self.assertEqual(calls, plan)
        self.assertEqual(len({site for batch in calls for site in batch}), 8)
        self.assertIn(np.asarray(rounds).dtype.kind, "iu")
        eq(rounds, [1] * 4 + [2] * 3 + [2 if early else 3])
        eq(log, np.column_stack([sites, replies[sites]]))

        expected = np.zeros(64, int)
        if changed and not bits[7]:
            # Contradiction revokes sharing for every group.
            expected[sites] = bits
        elif changed:
            expected[self.groups[changed]] = 1
        elif bits[7]:
            expected[self.groups[7]] = 1
        eq(decision, expected)
        old, old_log = previous.inspect(
            self.past, self.groups, lambda batch: replies[batch].tolist(), 7
        )
        eq(decision, old)
        eq(log, old_log)

    def test_early_confirmation_and_conflict(self):
        for bits in product((0, 1), repeat=8):
            if any(bits[:4]):
                with self.subTest(bits=bits):
                    self.check_path(bits, hidden=0)
                    self.check_path(bits, hidden=1)

    def test_late_confirmation_last_group_and_no_change(self):
        for tail in product((0, 1), repeat=4):
            bits = (0, 0, 0, 0, *tail)
            with self.subTest(bits=bits):
                self.check_path(bits, hidden=0)
                self.check_path(bits, hidden=1)
