"""Synthetic evidence for the single-ledger arm. No saved measurements."""

import unittest
from fractions import Fraction as F

import numpy as np
import rtm_repair_memodayledger_data as m
from rtm_repair_memodayledger_measure import posterior, probe


class LedgerMeasure(unittest.TestCase):
    def simulate(self, arm, conflicts, changes):
        order = list(reversed(range(32)))
        old = [(-1) ** i for i in range(32)]
        calls = []

        def query(site, ledger):
            changed = site in (changes if ledger else conflicts)
            result = -old[site] if changed else old[site]
            calls.append((site, result, ledger))
            return result

        log, prob = probe(query, old, order, arm)
        self.assertEqual(calls, log)
        self.assertEqual(len(log), 8)
        self.assertEqual([s for s, _, _ in log[:7]], order[:7])
        self.assertEqual([l for _, _, l in log], [0] * 7 + [int(arm != "cache")])
        return log[-1][0], prob

    def test_query_budget_and_address(self):
        for arm, site in zip(m.ARMS, (30, 31, 24, 24), strict=True):
            got, p = self.simulate(arm, {30, 28}, {30, 24})
            self.assertEqual(got, site)
            self.assertTrue(((0 <= p) & (p <= 1)).all())
            if arm != "cache":
                self.assertEqual(p[site], int(site in (30, 24)))
        self.assertEqual(self.simulate("conflict", set(), set())[0], 24)

    def test_regime_updates_other_conflicts(self):
        _, yes = self.simulate("conflict", {27, 29}, {29})
        _, no = self.simulate("conflict", {27, 29}, set())
        # The trusted conflict is a real change in 372/392 of the
        # high-change cases, and 20/392 of the low-change cases.
        high = F(372, 392)
        self.assertEqual(yes[27], float(high**2 + (1 - high) ** 2))
        self.assertEqual(no[27], float(2 * high * (1 - high)))
        self.assertEqual(yes[31], float(F(3, 158)))
        self.assertEqual(no[31], yes[31])
        self.assertGreater(yes[0], no[0])

    def test_cache_only_and_new_site(self):
        _, cache = self.simulate("cache", {28, 24}, {24})
        self.assertEqual(cache[24], 0.5)
        self.assertEqual(cache[28], 0.5)
        self.assertEqual(cache[0], 13 / 64)
        _, trusted = self.simulate("new", {28, 24}, {24})
        self.assertEqual(trusted[24], 1)
        self.assertEqual(trusted[28], float(F(12 * 372 + 20, 13 * 392)))
        np.testing.assert_array_equal(posterior(), [13 / 64, 3 / 158, 0.5])
        with self.assertRaises(ValueError):
            self.simulate("other", set(), set())
