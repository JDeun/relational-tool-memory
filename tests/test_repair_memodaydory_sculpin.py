import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sculpin as f


class Sculpin(unittest.TestCase):
    def test_tie_skips(self):
        self.assertFalse(f.Choice(Q(3), Q(3)).check)

    def test_shared_xor(self):
        self.assertEqual(f.report_one(Q(1)), Q(1, 8))

    def test_no_diff(self):
        self.assertEqual(f.belief(Q(1, 2), 8, 6), (Q(7, 8), Q(1, 2)))

    def test_receipt_only(self):
        old = Q(2, 3)
        self.assertLess(f.belief(old, 1, 1)[0], f.STAY)
        self.assertGreater(f.belief(old, 1, 0)[0], f.STAY)

    def test_skip_branch(self):
        chosen = f.Plan(False, ((1, 1, 1, -1),), Q())
        self.assertEqual(f.outcomes(Q(1), chosen), {None: (Q(1), Q(7, 2), Q(3, 4))})

    def test_actual_receipt(self):
        chosen = f.Plan(True, ((1, 1, 1, -1), (-1, -1, -1, 1)), Q())
        branches = f.outcomes(Q(1), chosen)
        self.assertEqual(branches[0][0], Q(7, 8))
        self.assertEqual(branches[1][0], Q(1, 8))

    def test_cost_mixture(self):
        a = {"check_by_tool": [Q(1), Q()], "cost": Q(1, 8)}
        b = {"check_by_tool": [Q(1), Q(1)], "cost": Q(1, 4)}
        self.assertEqual(
            f.mixture(a, b), {"check_by_tool": [Q(1), Q(1, 8)], "cost": Q(9, 64)}
        )
