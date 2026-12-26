import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_keelson as k


class KeelsonTest(unittest.TestCase):
    def test_counts(self):
        no, yes = list(k.update(1))
        self.assertEqual(yes[0], (Q(19, 32), Q(1, 2), Q(13, 32)))
        self.assertEqual(yes[1], Q(15, 32))
        self.assertEqual(no[1], Q(17, 32))
        self.assertEqual((no[2], yes[2]), (1, 0))

    def test_stop_and_reply_ties(self):
        # Line 0 is optimal only at 1/2. Line 1 duplicates its payoffs.
        changes = [[0, 0, 0] for _ in range(3)]
        k.add_curve((5, 5, 10, 0), (5, 5, 0, 10), 7, [(0, 1), (1, 2), (1, 1)], changes)
        self.assertEqual(changes, [[10, 0, 7], [-5, 5, -7], [-5, 5, 7]])

    def test_earlier_timing_preferred(self):
        # Tie between checking with perfect initial reward and perfect final reward.
        changes = [[0, 0, 0] for _ in range(3)]
        k.add_curve((0, 0, 12, 0), (0, 0, 0, 12), 1, [(0, 1), (1, 2), (1, 1)], changes)
        self.assertEqual(changes, [[12, 0, 1], [0, 0, 0], [-12, 12, 0]])

    def test_replies(self):
        # With X=Y=0 response equals G3. Audit reveals it exactly.
        a, b = [1, 0, 0, 0], [0, 0, 1, 0]
        actions = k.rewards([[1, 0, 1, 0]] + [a, b] * 3, 0, 0)
        self.assertEqual(actions, (256, 256) + (240, 496, -16, 240) * 3)

    def test_threshold(self):
        self.assertEqual(k.cross(Q(7, 8), Q(1, 2), Q(3, 4)), Q(1, 3))
        self.assertEqual(k.cross(Q(3, 4), Q(1, 4), Q(1, 2), Q(3, 4)), Q(1, 3))
        self.assertEqual(k.cross(0, 0, 0), "all")
        self.assertIsNone(k.cross(1, 1, 0))
        self.assertEqual(k.shift(Q(1, 3), Q(1, 4)), Q(5, 12))
