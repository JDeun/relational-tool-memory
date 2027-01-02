"""Exact checks at single reports and a one-event training horizon."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bluewax as b


class TestSharedReader(unittest.TestCase):
    def test_noise(self):
        self.assertEqual(b.ERROR, Q(1, 8))
        self.assertEqual(b.MISMATCH, (Q(7, 32), Q(13, 98)))
        # Conditioning on the common device then marginalizing it.
        p = Q(15, 16) * Q(1, 14) ** 2 + Q(1, 16) * Q(13, 14) ** 2
        self.assertEqual(b.joint(1, 1, -1, "B", -1), p)
        self.assertEqual(b.joint(1, 1, -1, "C", -1), Q(1, 64))
        self.assertEqual(b.joint(1, -1, -1, "B", -1), Q(317, 392))

    def test_known_devices(self):
        for shared, probe in enumerate(("B", "C")):
            action = b.policy(1 - shared, shared)
            self.assertEqual(
                action, (shared, b.Rule("stop", 1, 1), b.Rule(probe, 1, -1))
            )
            row = b.outcomes(shared, action)
            self.assertEqual(row[probe], Q(17, 112))
            self.assertEqual(row["negative"], Q(49, 64))
            self.assertEqual(row["accuracy"], Q(27, 28) + Q(49 - 27, 28 * 64))
            self.assertEqual(row["net"], row["accuracy"] - b.COST[probe] * Q(17, 112))

    def test_policy_threshold(self):
        # On A-, B is cheaper by 3/128 but loses the benefit of independent
        # information. At exact equality the registered order selects B.
        savings = Q(17, 112) * Q(3, 128)
        lost = Q(49 - 27, 28 * 64) - Q(317 - 27 * 23, 28 * 392)
        s = savings / lost
        self.assertTrue(0 < s < Q(1, 2))
        self.assertEqual(b.policy(1 - s, s)[2].action, "B")
        self.assertEqual(b.policy(1 - s, s + Q(1, 1000))[2].action, "C")

    def test_one_unlabelled_pair(self):
        # Agreement supports sharing; either record still leads to C on A-.
        groups = b.learned(1)
        for i, p in enumerate((Q(7, 32), Q(13, 98))):
            row = b.mean(i, groups[i])
            self.assertEqual(row["identified"], 1 - p if i else p)
            self.assertEqual(row["C"], Q(17, 112))
            self.assertEqual(row["B"], 0)
